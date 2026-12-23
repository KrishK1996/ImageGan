import os
import sys

import pytest
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import train_stylegan2 as t
from inference_stylegan2 import ImageGenerator

TINY = dict(image_size=16, latent_dim=16, channel_base=128, channel_max=16)


@pytest.fixture
def config(tmp_path):
    data = tmp_path / 'data'
    data.mkdir()
    for i in range(8):
        Image.effect_noise((24, 20), 60 + i).convert('RGB').save(data / f'{i}.png')
    return t.Config(data=str(data), output_dir=str(tmp_path / 'out'),
                    checkpoint_dir=str(tmp_path / 'ckpt'), batch_size=4, num_epochs=1,
                    num_workers=0, num_save_images=4, **TINY)


@pytest.mark.parametrize('size', [16, 64, 128])
def test_shapes(size):
    cfg = dict(image_size=size, latent_dim=16, num_channels=3, channel_base=512, channel_max=16)
    images = t.build_generator(cfg)(torch.randn(2, 16))
    assert images.shape == (2, 3, size, size)
    assert images.abs().max() <= 1
    assert t.build_discriminator(cfg)(images).shape == (2, 1)


def test_discriminator_output_layer_exists_before_first_forward():
    names = dict(t.Discriminator(16, channel_base=128, channel_max=16).named_parameters())
    assert 'final_linear.weight' in names


def test_dataset_counts_each_file_once(config):
    assert len(t.WikiArtDataset(config.data)) == 8


def test_train_resume_and_generate(config):
    t.train(config)
    latest = os.path.join(config.checkpoint_dir, 'latest.pt')
    first = torch.load(latest, weights_only=True)
    assert first['config']['image_size'] == 16

    config.resume_from, config.num_epochs = latest, 2
    t.train(config)
    second = torch.load(latest, weights_only=True)
    assert second['epoch'] == 2 and len(second['losses']['d_loss']) == 2
    key = 'final_linear.weight'
    assert not torch.equal(first['discriminator'][key], second['discriminator'][key])

    gen = ImageGenerator(os.path.join(config.checkpoint_dir, 'generator_ema.pt'), truncation=0.7)
    images = gen.generate_random(3, seed=1)
    assert images.shape == (3, 3, 16, 16) and 0 <= images.min() and images.max() <= 1
    assert gen.interpolate(4, 2, seed=1).shape[0] == 8


def test_ema_restores_weights():
    net = torch.nn.Linear(2, 2)
    ema = t.EMA(net, beta=0.5)
    with torch.no_grad():
        net.weight.add_(1)
    trained = net.weight.detach().clone()
    ema.update()
    ema.apply_shadow()
    assert not torch.equal(net.weight, trained)
    ema.restore()
    assert torch.equal(net.weight, trained)


def test_flags_reach_config():
    cfg = t.parse_args(['--image-size', '64', '--no-use-amp', '--lr-g', '0.001'])
    assert (cfg.image_size, cfg.use_amp, cfg.lr_g) == (64, False, 0.001)
