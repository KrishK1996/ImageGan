"""
Create the result images and compute FID for a trained generator.

    python evaluate.py --checkpoint models/generator_ema.pt --real data/landscapes
"""

import argparse
import json
import tempfile
import time
from pathlib import Path

import torch
from torchvision.utils import save_image

from inference_stylegan2 import ImageGenerator


def compute_fid(gen, real_dir, num_images, batch_size=50):
    """FID between the training images and freshly generated ones (no truncation)"""
    from pytorch_fid.fid_score import calculate_fid_given_paths

    torch.manual_seed(1234)
    with tempfile.TemporaryDirectory() as tmp:
        for start in range(0, num_images, batch_size):
            images = gen.generate_random(min(batch_size, num_images - start))
            for i, image in enumerate(images):
                save_image(image, Path(tmp) / f'{start + i:06d}.png')
        return float(calculate_fid_given_paths(
            [str(real_dir), tmp], batch_size, gen.device, 2048, num_workers=2))


def write_summary(out, metrics):
    """Write results/README.md from the measured numbers"""
    log_path = out / 'training_log.json'
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    size = log.get('config', {}).get('image_size', '?')
    rows = [('Resolution', f'{size}x{size}'),
            ('Training images', f"{log.get('dataset_size', 0):,}"),
            ('Epochs', log.get('epochs', '?')),
            ('Images shown to the model', f"{log.get('images_seen', 0):,}"),
            ('FID (lower is better)', metrics.get('fid', 'not measured')),
            ('Generation speed', f"{metrics['images_per_second']} images/s on {metrics['device']}")]
    lines = ['# Results', '', 'Written automatically by `evaluate.py` after training.', '',
             '| Measure | Value |', '|---|---|', *(f'| {k} | {v} |' for k, v in rows), '']
    if 'fid' in metrics:
        lines += [f"FID compares {metrics['fid_generated_images']:,} generated images (no truncation) "
                  f"with all {metrics['fid_real_images']:,} training images.", '']
    for title, name in [('Samples (truncation 0.8)', 'samples_truncation_0.8.png'),
                        ('Samples (no truncation)', 'samples.png'),
                        ('Moving between random latents', 'interpolations.png'),
                        ('Training losses', 'training_losses.png')]:
        if (out / name).exists():
            lines += [f'## {title}', '', f'![{title}]({name})', '']
    (out / 'README.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description='Evaluate a trained generator')
    parser.add_argument('--checkpoint', default='models/generator_ema.pt')
    parser.add_argument('--real', type=Path, help='training images; FID is skipped if omitted')
    parser.add_argument('--fid-images', type=int, default=10000)
    parser.add_argument('--out', type=Path, default=Path('results'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    gen = ImageGenerator(args.checkpoint, truncation=0.8)
    gen.save_images(gen.generate_random(64, seed=42), args.out / 'samples_truncation_0.8.png')
    gen.save_images(gen.interpolate(10, 5, seed=7), args.out / 'interpolations.png', nrow=10)
    gen.truncation = 1.0
    gen.save_images(gen.generate_random(64, seed=42), args.out / 'samples.png')

    start = time.time()
    gen.generate_random(128, seed=1)
    metrics = {'images_per_second': round(128 / (time.time() - start), 1),
               'device': str(gen.device)}
    if args.real:
        metrics['fid'] = round(compute_fid(gen, args.real, args.fid_images), 2)
        metrics['fid_generated_images'] = args.fid_images
        metrics['fid_real_images'] = sum(1 for _ in args.real.glob('*.png'))
    (args.out / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    write_summary(args.out, metrics)
    print(metrics)


if __name__ == '__main__':
    main()
