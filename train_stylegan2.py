"""
Style-based GAN training script (WikiArt).

The generator follows StyleGAN (mapping network, learned constant, AdaIN,
per-layer noise); the discriminator uses the StyleGAN2 training recipe
(non-saturating loss, lazy R1, minibatch stddev, equalized learning rate).

Runs on a GPU, or on a CPU with smaller settings:
    python train_stylegan2.py --data data/landscapes --image-size 64 \\
        --channel-base 2048 --channel-max 256 --latent-dim 128
"""

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import make_grid, save_image

# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class Config:
    # Paths
    data: str = "/kaggle/input/wikiart"
    output_dir: str = "outputs"
    checkpoint_dir: str = "checkpoints"

    # Training
    image_size: int = 128
    batch_size: int = 16
    num_epochs: int = 100
    max_minutes: float = 0.0  # stop cleanly after this long (0 = no limit)
    lr_g: float = 0.002
    lr_d: float = 0.002
    beta1: float = 0.0
    beta2: float = 0.99
    num_workers: int = 2
    seed: int = 42

    # Model: channels at a resolution = min(channel_max, channel_base / resolution)
    latent_dim: int = 512
    num_channels: int = 3
    channel_base: int = 8192
    channel_max: int = 512

    # Stability
    r1_gamma: float = 2.0
    lazy_reg_interval: int = 16
    ema_beta: float = 0.999

    # Logging
    save_interval: int = 4
    checkpoint_interval: int = 4
    num_save_images: int = 64

    # Mixed precision (only used on CUDA)
    use_amp: bool = True

    # Resume
    resume_from: Optional[str] = None


# ============================================================================
# DATASET
# ============================================================================

class WikiArtDataset(Dataset):
    """WikiArt Dataset Loader with preprocessing"""
    
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        
        valid_extensions = {'.jpg', '.jpeg', '.png'}
        
        # Compare lower-cased suffixes so nothing is counted twice on Windows
        self.image_paths = sorted(
            p for p in self.root_dir.rglob('*') if p.suffix.lower() in valid_extensions
        )
        
        print(f"Found {len(self.image_paths)} images in WikiArt dataset")
        
        if len(self.image_paths) == 0:
            raise ValueError(f"No images found in {root_dir}")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            return self.__getitem__((idx + 1) % len(self))


def get_transforms(image_size):
    """Data augmentation and preprocessing pipeline"""
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])


# ============================================================================
# ARCHITECTURE
# ============================================================================

class EqualizedLinear(nn.Module):
    """Linear layer with equalized learning rate"""
    
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.scale = (2 / in_features) ** 0.5
    
    def forward(self, x):
        return nn.functional.linear(x, self.weight * self.scale, self.bias)


class EqualizedConv2d(nn.Module):
    """Conv2d layer with equalized learning rate"""
    
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size)
        )
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.scale = (2 / (in_channels * kernel_size ** 2)) ** 0.5
        self.stride = stride
        self.padding = padding
    
    def forward(self, x):
        return nn.functional.conv2d(
            x, self.weight * self.scale, self.bias,
            stride=self.stride, padding=self.padding
        )


class NoiseInjection(nn.Module):
    """Add learned-strength noise to feature maps"""
    
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1, channels, 1, 1))
    
    def forward(self, x, noise=None):
        if noise is None:
            noise = torch.randn(x.size(0), 1, x.size(2), x.size(3), device=x.device)
        return x + self.weight * noise


class AdaIN(nn.Module):
    """Adaptive Instance Normalization"""
    
    def __init__(self, channels, latent_dim):
        super().__init__()
        self.norm = nn.InstanceNorm2d(channels)
        self.style = EqualizedLinear(latent_dim, channels * 2)
        # Start at scale 1, shift 0 so features are not zeroed out at init
        self.style.bias.data[:channels] = 1.0
    
    def forward(self, x, w):
        style = self.style(w).unsqueeze(2).unsqueeze(3)
        gamma, beta = style.chunk(2, 1)
        return gamma * self.norm(x) + beta


class Blur(nn.Module):
    """Low-pass filter for antialiasing"""
    def __init__(self, channels):
        super().__init__()
        f = torch.tensor([1, 2, 1], dtype=torch.float32)
        kernel = f.unsqueeze(0) * f.unsqueeze(1)
        kernel = kernel / kernel.sum()
        kernel = kernel.view(1, 1, 3, 3).repeat(channels, 1, 1, 1)
        self.register_buffer('kernel', kernel)
        self.channels = channels

    def forward(self, x):
        return nn.functional.conv2d(x, self.kernel, padding=1, groups=self.channels)


class PixelNorm(nn.Module):
    """Normalizes the latent space Z"""
    def __init__(self, epsilon=1e-8):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, x):
        return x * torch.rsqrt(torch.mean(x ** 2, dim=1, keepdim=True) + self.epsilon)


class MappingNetwork(nn.Module):
    """Maps latent z to intermediate latent w"""
    
    def __init__(self, latent_dim=512, num_layers=8):
        super().__init__()
        layers = [PixelNorm()]
        for _ in range(num_layers):
            layers.extend([
                EqualizedLinear(latent_dim, latent_dim),
                nn.LeakyReLU(0.2)
            ])
        self.mapping = nn.Sequential(*layers)
    
    def forward(self, z):
        return self.mapping(z)


class SynthesisBlock(nn.Module):
    """Two convolutions, each with noise and AdaIN style modulation"""
    
    def __init__(self, in_channels, out_channels, latent_dim):
        super().__init__()
        self.conv1 = EqualizedConv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = EqualizedConv2d(out_channels, out_channels, 3, padding=1)
        self.noise1 = NoiseInjection(out_channels)
        self.noise2 = NoiseInjection(out_channels)
        self.adain1 = AdaIN(out_channels, latent_dim)
        self.adain2 = AdaIN(out_channels, latent_dim)
        self.activation = nn.LeakyReLU(0.2)
    
    def forward(self, x, w):
        x = self.conv1(x)
        x = self.noise1(x)
        x = self.activation(x)
        x = self.adain1(x, w)
        
        x = self.conv2(x)
        x = self.noise2(x)
        x = self.activation(x)
        x = self.adain2(x, w)
        
        return x


class Generator(nn.Module):
    """Style-based generator (fixed output resolution)"""

    def __init__(self, latent_dim=512, image_size=128, channels=3,
                 channel_base=8192, channel_max=512):
        super().__init__()

        self.latent_dim = latent_dim
        self.mapping = MappingNetwork(latent_dim)
        self.log_size = int(np.log2(image_size))
        self.num_layers = self.log_size - 2

        self.constant = nn.Parameter(torch.randn(1, channel_max, 4, 4))

        self.blocks = nn.ModuleList()
        self.blurs = nn.ModuleList()
        in_channels = channel_max

        for i in range(self.num_layers):
            current_size = 4 * (2 ** (i + 1))
            out_channels = min(channel_max, channel_base // current_size)
            self.blocks.append(SynthesisBlock(in_channels, out_channels, latent_dim))
            self.blurs.append(Blur(in_channels))
            in_channels = out_channels

        self.to_rgb = EqualizedConv2d(in_channels, channels, 1)
        self.tanh = nn.Tanh()

    @torch.no_grad()
    def mean_w(self, num_samples=4096):
        """Average latent, used by the truncation trick"""
        p = self.constant
        z = torch.randn(num_samples, self.latent_dim, device=p.device, dtype=p.dtype)
        return self.mapping(z).mean(0, keepdim=True)

    def forward(self, z, truncation=1.0, w_mean=None):
        batch_size = z.size(0)
        w = self.mapping(z)
        if w_mean is not None:
            w = w_mean + truncation * (w - w_mean)
        x = self.constant.expand(batch_size, -1, -1, -1)

        for block, blur in zip(self.blocks, self.blurs):
            x = nn.functional.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = blur(x)
            x = block(x, w)

        x = self.to_rgb(x)
        return self.tanh(x)


class Discriminator(nn.Module):
    """Convolutional discriminator with minibatch stddev"""

    def __init__(self, image_size=128, channels=3, channel_base=8192, channel_max=512):
        super().__init__()
        self.log_size = int(np.log2(image_size))
        
        in_channels = min(channel_max, channel_base // image_size)
        self.from_rgb = EqualizedConv2d(channels, in_channels, 1)

        layers = []
        current_size = image_size

        # Downsample until reaching 4×4 feature map
        for i in range(self.log_size - 2):
            out_channels = min(channel_max, channel_base // (current_size // 2))

            layers.extend([
                EqualizedConv2d(in_channels, in_channels, 3, padding=1),
                nn.LeakyReLU(0.2),
                Blur(in_channels),
                EqualizedConv2d(in_channels, out_channels, 3, padding=1, stride=2),
                nn.LeakyReLU(0.2)
            ])

            in_channels = out_channels
            current_size = current_size // 2

        self.conv_blocks = nn.Sequential(*layers)

        # Final conv after minibatch stddev
        self.final_conv = EqualizedConv2d(in_channels + 1, in_channels, 3, padding=1)

        # The feature map is always 4x4 here. This layer must exist before the
        # optimizer is built, otherwise it is never trained.
        self.final_linear = EqualizedLinear(in_channels * 4 * 4, 1)

    def minibatch_stddev(self, x):
        batch_size, _, height, width = x.shape

        stddev = torch.sqrt(x.var(0, unbiased=False) + 1e-8)
        mean_stddev = stddev.mean().expand(batch_size, 1, height, width)

        return torch.cat([x, mean_stddev], 1)

    def forward(self, x):
        x = self.from_rgb(x)
        x = self.conv_blocks(x)

        x = self.minibatch_stddev(x)

        x = self.final_conv(x)
        x = nn.functional.leaky_relu(x, 0.2)

        # Flatten
        x = x.flatten(1)

        return self.final_linear(x)


# ============================================================================
# TRAINING UTILITIES
# ============================================================================

def r1_regularization(real_pred, real_img):
    """R1 gradient penalty for discriminator"""
    grad_real = torch.autograd.grad(
        outputs=real_pred.sum(),
        inputs=real_img,
        create_graph=True,
        retain_graph=True
    )[0]
    grad_penalty = (grad_real.view(grad_real.size(0), -1).norm(2, dim=1) ** 2).mean()
    return grad_penalty


class EMA:
    """Exponential Moving Average for Generator"""
    
    def __init__(self, model, beta=0.999):
        self.model = model
        self.beta = beta
        self.shadow = {}
        self.backup = {}
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = self.beta * self.shadow[name] + (1 - self.beta) * param.data
    
    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]
    
    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]


def unwrap(model):
    """Return the underlying model when wrapped in DataParallel"""
    return model.module if isinstance(model, nn.DataParallel) else model


def build_generator(cfg):
    """Build a generator from a config dict"""
    return Generator(
        latent_dim=cfg['latent_dim'],
        image_size=cfg['image_size'],
        channels=cfg['num_channels'],
        channel_base=cfg['channel_base'],
        channel_max=cfg['channel_max'],
    )


def build_discriminator(cfg):
    """Build a discriminator from a config dict"""
    return Discriminator(
        image_size=cfg['image_size'],
        channels=cfg['num_channels'],
        channel_base=cfg['channel_base'],
        channel_max=cfg['channel_max'],
    )


def save_checkpoint(path, epoch, images_seen, generator, discriminator,
                    g_optimizer, d_optimizer, g_ema, losses, config):
    """Save everything needed to resume training"""
    torch.save({
        'epoch': epoch,
        'images_seen': images_seen,
        'generator': unwrap(generator).state_dict(),
        'discriminator': unwrap(discriminator).state_dict(),
        'g_optimizer': g_optimizer.state_dict(),
        'd_optimizer': d_optimizer.state_dict(),
        'g_ema_shadow': g_ema.shadow,
        'losses': losses,
        'config': asdict(config),
    }, path)
    print(f"Checkpoint saved: {path}", flush=True)


def load_checkpoint(path, generator, discriminator, g_optimizer, d_optimizer, g_ema, device):
    """Restore a training checkpoint"""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    unwrap(generator).load_state_dict(ckpt['generator'])
    unwrap(discriminator).load_state_dict(ckpt['discriminator'])
    g_optimizer.load_state_dict(ckpt['g_optimizer'])
    d_optimizer.load_state_dict(ckpt['d_optimizer'])
    g_ema.shadow = ckpt['g_ema_shadow']
    return ckpt['epoch'], ckpt['images_seen'], ckpt['losses']


def export_generator(path, generator, g_ema, epoch, images_seen, config):
    """Save only the EMA generator, in half precision, for inference"""
    state = dict(unwrap(generator).state_dict())
    state.update(g_ema.shadow)
    torch.save({
        'epoch': epoch,
        'images_seen': images_seen,
        'generator': {k: v.detach().cpu().half() for k, v in state.items()},
        'config': asdict(config),
    }, path)
    print(f"Generator exported: {path}", flush=True)


def load_generator(path, device='cpu'):
    """Load a generator from an exported file or a full training checkpoint"""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    generator = build_generator(ckpt['config'])
    state = dict(ckpt['generator'])
    state.update(ckpt.get('g_ema_shadow', {}))
    generator.load_state_dict(state)
    return generator.to(device).float().eval(), ckpt


def plot_losses(losses, path):
    """Plot the per-epoch average losses"""
    epochs = range(1, len(losses['d_loss']) + 1)
    plt.figure(figsize=(9, 4.5))
    plt.plot(epochs, losses['d_loss'], label='Discriminator')
    plt.plot(epochs, losses['g_loss'], label='Generator')
    plt.xlabel('Epoch')
    plt.ylabel('Average loss')
    plt.title('Training losses')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


# ============================================================================
# TRAINING LOOP
# ============================================================================

def train(config):
    started = time.time()
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    os.makedirs(config.output_dir, exist_ok=True)
    os.makedirs(config.checkpoint_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = config.use_amp and device.type == 'cuda'
    print(f"Using device: {device}")

    dataset = WikiArtDataset(config.data, transform=get_transforms(config.image_size))
    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=device.type == 'cuda',
        persistent_workers=config.num_workers > 0,
        drop_last=True,
    )
    if len(dataloader) == 0:
        raise ValueError("Dataset is smaller than one batch")

    generator = build_generator(asdict(config)).to(device)
    discriminator = build_discriminator(asdict(config)).to(device)
    print(f"Generator parameters: {sum(p.numel() for p in generator.parameters()):,}")
    print(f"Discriminator parameters: {sum(p.numel() for p in discriminator.parameters()):,}")

    # EMA tracks the unwrapped model so its keys never get a "module." prefix
    g_ema = EMA(generator, beta=config.ema_beta)
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs")
        generator = nn.DataParallel(generator)
        discriminator = nn.DataParallel(discriminator)

    betas = (config.beta1, config.beta2)
    g_optimizer = optim.Adam(generator.parameters(), lr=config.lr_g, betas=betas)
    d_optimizer = optim.Adam(discriminator.parameters(), lr=config.lr_d, betas=betas)
    scaler_g = torch.amp.GradScaler(device.type, enabled=use_amp)
    scaler_d = torch.amp.GradScaler(device.type, enabled=use_amp)

    losses = {'d_loss': [], 'g_loss': []}
    start_epoch, images_seen = 0, 0
    if config.resume_from:
        start_epoch, images_seen, losses = load_checkpoint(
            config.resume_from, generator, discriminator,
            g_optimizer, d_optimizer, g_ema, device
        )
        print(f"Resumed from epoch {start_epoch}")
        torch.manual_seed(config.seed + start_epoch)  # do not replay the first run's noise

    # Own random stream, so the preview grid uses the same latents after a resume
    fixed_z = torch.randn(
        config.num_save_images, config.latent_dim,
        generator=torch.Generator().manual_seed(config.seed)
    ).to(device)

    def save_samples(epoch):
        g_ema.apply_shadow()
        net = unwrap(generator)
        with torch.no_grad():
            fakes = torch.cat([net(z) for z in fixed_z.split(16)])
        g_ema.restore()
        path = os.path.join(config.output_dir, f'samples_epoch_{epoch:04d}.png')
        save_image(make_grid((fakes + 1) / 2, nrow=8), path)

    def out_of_time():
        return config.max_minutes > 0 and time.time() - started > config.max_minutes * 60

    global_step = start_epoch * len(dataloader)
    epoch, stop = start_epoch, False

    while epoch < config.num_epochs and not stop:
        totals, steps = {'d': 0.0, 'g': 0.0}, 0

        for real_imgs in dataloader:
            real_imgs = real_imgs.to(device)
            batch_size = real_imgs.size(0)

            # --- Discriminator ---
            discriminator.requires_grad_(True)
            d_optimizer.zero_grad(set_to_none=True)
            z = torch.randn(batch_size, config.latent_dim, device=device)
            with torch.autocast(device.type, enabled=use_amp):
                with torch.no_grad():
                    fake_imgs = generator(z)
                real_pred = discriminator(real_imgs)
                fake_pred = discriminator(fake_imgs)
                d_loss = (nn.functional.softplus(-real_pred).mean()
                          + nn.functional.softplus(fake_pred).mean())
            scaler_d.scale(d_loss).backward()

            if global_step % config.lazy_reg_interval == 0:
                # Full precision: the penalty overflows easily in half precision
                real_r1 = real_imgs.detach().float().requires_grad_(True)
                penalty = r1_regularization(discriminator(real_r1), real_r1)
                r1_loss = config.r1_gamma / 2 * penalty * config.lazy_reg_interval
                scaler_d.scale(r1_loss).backward()

            scaler_d.step(d_optimizer)
            scaler_d.update()

            # --- Generator (discriminator frozen, which saves a lot of work) ---
            discriminator.requires_grad_(False)
            g_optimizer.zero_grad(set_to_none=True)
            z = torch.randn(batch_size, config.latent_dim, device=device)
            with torch.autocast(device.type, enabled=use_amp):
                g_loss = nn.functional.softplus(-discriminator(generator(z))).mean()
            scaler_g.scale(g_loss).backward()
            scaler_g.step(g_optimizer)
            scaler_g.update()
            g_ema.update()

            d_value, g_value = d_loss.item(), g_loss.item()
            if not np.isfinite(d_value + g_value):
                raise RuntimeError(f"Training diverged at step {global_step}")
            totals['d'] += d_value
            totals['g'] += g_value
            steps += 1
            global_step += 1
            images_seen += batch_size

            if out_of_time():
                stop = True
                break

        epoch += 1
        losses['d_loss'].append(totals['d'] / steps)
        losses['g_loss'].append(totals['g'] / steps)
        print(f"Epoch {epoch}/{config.num_epochs} | D {losses['d_loss'][-1]:.4f} | "
              f"G {losses['g_loss'][-1]:.4f} | {images_seen:,} images | "
              f"{(time.time() - started) / 60:.1f} min", flush=True)

        if epoch % config.save_interval == 0:
            save_samples(epoch)
        if epoch % config.checkpoint_interval == 0:
            save_checkpoint(os.path.join(config.checkpoint_dir, 'latest.pt'),
                            epoch, images_seen, generator, discriminator,
                            g_optimizer, d_optimizer, g_ema, losses, config)

    save_samples(epoch)
    save_checkpoint(os.path.join(config.checkpoint_dir, 'latest.pt'),
                    epoch, images_seen, generator, discriminator,
                    g_optimizer, d_optimizer, g_ema, losses, config)
    export_generator(os.path.join(config.checkpoint_dir, 'generator_ema.pt'),
                     generator, g_ema, epoch, images_seen, config)
    plot_losses(losses, os.path.join(config.output_dir, 'training_losses.png'))
    with open(os.path.join(config.output_dir, 'training_log.json'), 'w') as f:
        json.dump({'epochs': epoch, 'images_seen': images_seen,
                   'dataset_size': len(dataset),
                   'minutes_this_run': round((time.time() - started) / 60, 1),
                   'losses': losses, 'config': asdict(config)}, f, indent=2)
    print("Training completed!")


def parse_args(argv=None):
    """Every Config field is available as a --flag"""
    parser = argparse.ArgumentParser(description='Train a style-based GAN')
    for f in fields(Config):
        flag = '--' + f.name.replace('_', '-')
        if isinstance(f.default, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        else:
            kind = str if f.default is None else type(f.default)
            parser.add_argument(flag, type=kind, default=f.default)
    return Config(**vars(parser.parse_args(argv)))


if __name__ == '__main__':
    train(parse_args())
