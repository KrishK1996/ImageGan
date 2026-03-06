"""
StyleGAN2-ADA Training Script for WikiArt Dataset
Optimized for Google Colab T4 GPU with stability features
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import save_image, make_grid
import numpy as np
from PIL import Image
import os
from pathlib import Path
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
from torch.cuda.amp import autocast, GradScaler
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    # Paths (Updated for Kaggle Structure)
    dataset_path = "/kaggle/input/wikiart"  # Ensure your Kaggle dataset name matches
    output_dir = "/kaggle/working/StyleGAN2_Output"
    checkpoint_dir = "/kaggle/working/StyleGAN2_Checkpoints"
    
    # Training
    image_size = 128
    batch_size = 16
    num_epochs = 100
    lr_g = 0.002
    lr_d = 0.002
    beta1 = 0.0
    beta2 = 0.99
    
    # Model
    latent_dim = 512
    num_channels = 3
    
    # Stability
    r1_gamma = 2.0  # Proper R1 gamma for 128x128 mode
    lazy_reg_interval = 16
    ema_beta = 0.999
    
    # Logging
    save_interval = 4
    checkpoint_interval = 4
    num_save_images = 64
    
    # Mixed precision
    use_amp = True
    
    # Resume
    resume_from = None

config = Config()


# ============================================================================
# DATASET
# ============================================================================

class WikiArtDataset(Dataset):
    """WikiArt Dataset Loader with preprocessing"""
    
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        
        self.image_paths = []
        valid_extensions = {'.jpg', '.jpeg', '.png', '.JPEG', '.JPG', '.PNG'}
        
        for ext in valid_extensions:
            self.image_paths.extend(list(self.root_dir.rglob(f'*{ext}')))
        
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
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])


# ============================================================================
# STYLEGAN2 ARCHITECTURE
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
    """Add noise to feature maps (StyleGAN2)"""
    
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
    """StyleGAN2 Synthesis Block"""
    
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
    """StyleGAN2-like Generator (Fixed Output Resolution)"""

    def __init__(self, latent_dim=512, image_size=128, channels=3):
        super().__init__()

        self.mapping = MappingNetwork(latent_dim)
        self.log_size = int(np.log2(image_size))
        self.num_layers = self.log_size - 2

        self.constant = nn.Parameter(torch.randn(1, 512, 4, 4))

        self.blocks = nn.ModuleList()
        self.blurs = nn.ModuleList()
        in_channels = 512

        for i in range(self.num_layers):
            current_size = 4 * (2 ** (i + 1))
            out_channels = min(512, int(8192 / current_size))
            self.blocks.append(SynthesisBlock(in_channels, out_channels, latent_dim))
            self.blurs.append(Blur(in_channels))
            in_channels = out_channels

        self.to_rgb = EqualizedConv2d(in_channels, channels, 1)
        self.tanh = nn.Tanh()

    def forward(self, z):
        batch_size = z.size(0)
        w = self.mapping(z)
        x = self.constant.expand(batch_size, -1, -1, -1)

        for block, blur in zip(self.blocks, self.blurs):
            x = nn.functional.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = blur(x)
            x = block(x, w)

        x = self.to_rgb(x)
        return self.tanh(x)


class Discriminator(nn.Module):
    """StyleGAN2-like Discriminator with Dynamic Final Layer"""

    def __init__(self, image_size=128, channels=3):
        super().__init__()
        self.log_size = int(np.log2(image_size))
        
        in_channels = min(512, int(8192 / image_size))
        self.from_rgb = EqualizedConv2d(channels, in_channels, 1)

        layers = []
        current_size = image_size

        # Downsample until reaching 4×4 feature map
        for i in range(self.log_size - 2):
            out_channels = min(512, int(8192 / (current_size // 2)))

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

        # Dynamic final linear (avoids shape mismatch forever)
        self.final_linear = None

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
        x = x.view(x.size(0), -1)

        # Create Linear once dynamically
        if self.final_linear is None:
            self.final_linear = EqualizedLinear(x.shape[1], 1).to(x.device)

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


def get_model_state(model):
    """Handle saving state dict with optional DataParallel"""
    if isinstance(model, nn.DataParallel):
        return model.module.state_dict()
    return model.state_dict()


def save_checkpoint(epoch, generator, discriminator, g_optimizer, d_optimizer, 
                    g_ema, losses, config):
    """Save training checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'generator': get_model_state(generator),
        'discriminator': get_model_state(discriminator),
        'g_optimizer': g_optimizer.state_dict(),
        'd_optimizer': d_optimizer.state_dict(),
        'g_ema_shadow': g_ema.shadow,
        'losses': losses,
        'config': vars(config)
    }
    
    path = os.path.join(config.checkpoint_dir, f'checkpoint_epoch_{epoch}.pt')
    torch.save(checkpoint, path)
    print(f"Checkpoint saved: {path}")


def load_checkpoint(path, generator, discriminator, g_optimizer, d_optimizer, g_ema):
    """Load training checkpoint"""
    checkpoint = torch.load(path)
    
    if isinstance(generator, nn.DataParallel):
        generator.module.load_state_dict(checkpoint['generator'])
    else:
        generator.load_state_dict(checkpoint['generator'])
        
    if isinstance(discriminator, nn.DataParallel):
        discriminator.module.load_state_dict(checkpoint['discriminator'])
    else:
        discriminator.load_state_dict(checkpoint['discriminator'])
        
    g_optimizer.load_state_dict(checkpoint['g_optimizer'])
    d_optimizer.load_state_dict(checkpoint['d_optimizer'])
    g_ema.shadow = checkpoint['g_ema_shadow']
    
    return checkpoint['epoch'], checkpoint['losses']


# ============================================================================
# TRAINING LOOP
# ============================================================================

def train():
    os.makedirs(config.output_dir, exist_ok=True)
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    dataset = WikiArtDataset(
        config.dataset_path,
        transform=get_transforms(config.image_size)
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True
    )
    
    generator = Generator(
        latent_dim=config.latent_dim,
        image_size=config.image_size,
        channels=config.num_channels
    ).to(device)
    
    discriminator = Discriminator(
        image_size=config.image_size,
        channels=config.num_channels
    ).to(device)

    # Wrap in DataParallel if multiple GPUs are available (e.g. Kaggle T4x2)
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs for parallel processing!")
        generator = nn.DataParallel(generator)
        discriminator = nn.DataParallel(discriminator)
    
    print(f"Generator parameters: {sum(p.numel() for p in generator.parameters()):,}")
    print(f"Discriminator parameters: {sum(p.numel() for p in discriminator.parameters()):,}")
    
    g_optimizer = optim.Adam(generator.parameters(), lr=config.lr_g, betas=(config.beta1, config.beta2))
    d_optimizer = optim.Adam(discriminator.parameters(), lr=config.lr_d, betas=(config.beta1, config.beta2))
    
    g_ema = EMA(generator, beta=config.ema_beta)
    
    scaler_g = GradScaler() if config.use_amp else None
    scaler_d = GradScaler() if config.use_amp else None
    
    losses = {'d_loss': [], 'g_loss': [], 'd_real': [], 'd_fake': [], 'r1': []}
    start_epoch = 0
    
    if config.resume_from and os.path.exists(config.resume_from):
        start_epoch, losses = load_checkpoint(
            config.resume_from, generator, discriminator,
            g_optimizer, d_optimizer, g_ema
        )
        print(f"Resumed from epoch {start_epoch}")
    
    fixed_z = torch.randn(config.num_save_images, config.latent_dim, device=device)
    
    global_step = 0
    
    for epoch in range(start_epoch, config.num_epochs):
        generator.train()
        discriminator.train()
        
        epoch_d_loss = 0
        epoch_g_loss = 0
        
        pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{config.num_epochs}')
        
        for batch_idx, real_imgs in enumerate(pbar):
            real_imgs = real_imgs.to(device)
            batch_size = real_imgs.size(0)
            
            # Train Discriminator
            d_optimizer.zero_grad()
            
            real_imgs.requires_grad = True
            
            with autocast(enabled=config.use_amp):
                real_pred = discriminator(real_imgs)
                d_loss_real = nn.functional.softplus(-real_pred).mean()
            
            z = torch.randn(batch_size, config.latent_dim, device=device)
            with torch.no_grad():
                fake_imgs = generator(z)
            
            with autocast(enabled=config.use_amp):
                fake_pred = discriminator(fake_imgs.detach())
                d_loss_fake = nn.functional.softplus(fake_pred).mean()
                d_loss = d_loss_real + d_loss_fake
            
            if config.use_amp:
                scaler_d.scale(d_loss).backward(retain_graph=True)
            else:
                d_loss.backward(retain_graph=True)
            
            r1_loss = 0
            if global_step % config.lazy_reg_interval == 0:
                # Compute R1 in FP32 to prevent NaN scaling issues in Mixed Precision
                real_imgs.requires_grad = True
                with autocast(enabled=False):
                    real_pred_fp32 = discriminator(real_imgs.float())
                    r1_penalty = r1_regularization(real_pred_fp32, real_imgs.float())
                
                r1_loss = config.r1_gamma / 2 * r1_penalty * config.lazy_reg_interval
                
                if config.use_amp:
                    scaler_d.scale(r1_loss).backward()
                else:
                    r1_loss.backward()
            
            if config.use_amp:
                scaler_d.step(d_optimizer)
                scaler_d.update()
            else:
                d_optimizer.step()
            
            # Train Generator
            g_optimizer.zero_grad()
            
            z = torch.randn(batch_size, config.latent_dim, device=device)
            
            with autocast(enabled=config.use_amp):
                fake_imgs = generator(z)
                fake_pred = discriminator(fake_imgs)
                g_loss = nn.functional.softplus(-fake_pred).mean()
            
            if config.use_amp:
                scaler_g.scale(g_loss).backward()
                scaler_g.step(g_optimizer)
                scaler_g.update()
            else:
                g_loss.backward()
                g_optimizer.step()
            
            g_ema.update()
            
            epoch_d_loss += d_loss.item()
            epoch_g_loss += g_loss.item()
            
            pbar.set_postfix({
                'D_loss': f'{d_loss.item():.4f}',
                'G_loss': f'{g_loss.item():.4f}',
                'D_real': f'{real_pred.mean().item():.4f}',
                'D_fake': f'{fake_pred.mean().item():.4f}'
            })
            
            global_step += 1
        
        avg_d_loss = epoch_d_loss / len(dataloader)
        avg_g_loss = epoch_g_loss / len(dataloader)
        
        losses['d_loss'].append(avg_d_loss)
        losses['g_loss'].append(avg_g_loss)
        
        print(f"Epoch {epoch+1} - D_loss: {avg_d_loss:.4f}, G_loss: {avg_g_loss:.4f}")
        
        if (epoch + 1) % config.save_interval == 0:
            generator.eval()
            with torch.no_grad():
                g_ema.apply_shadow()
                fake_imgs = generator(fixed_z)
                g_ema.restore()
                
                fake_imgs = (fake_imgs + 1) / 2
                
                grid = make_grid(fake_imgs, nrow=8, normalize=False)
                save_path = os.path.join(config.output_dir, f'samples_epoch_{epoch+1}.png')
                save_image(grid, save_path)
                print(f"Samples saved: {save_path}")
            
            generator.train()
        
        if (epoch + 1) % config.checkpoint_interval == 0:
            save_checkpoint(epoch + 1, generator, discriminator, 
                          g_optimizer, d_optimizer, g_ema, losses, config)
    
    save_checkpoint(config.num_epochs, generator, discriminator,
                   g_optimizer, d_optimizer, g_ema, losses, config)
    
    plt.figure(figsize=(10, 5))
    plt.plot(losses['d_loss'], label='Discriminator Loss')
    plt.plot(losses['g_loss'], label='Generator Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training Losses')
    plt.savefig(os.path.join(config.output_dir, 'training_losses.png'))
    plt.close()
    
    print("Training completed!")


if __name__ == '__main__':
    train()