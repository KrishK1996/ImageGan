"""
Inference script
Generate images and latent interpolations from a trained model
"""

import torch
from torchvision.utils import save_image, make_grid
import numpy as np
import argparse
import os

from train_stylegan2 import load_generator


class ImageGenerator:
    """Wrapper for generating images with a trained generator"""
    
    def __init__(self, checkpoint_path, device='cuda', truncation=1.0):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        self.generator, checkpoint = load_generator(checkpoint_path, self.device)
        self.latent_dim = checkpoint['config']['latent_dim']
        self.truncation = truncation
        # Own random stream, so loading a model never changes the global seed
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.w_mean = self.generator.mean_w()
        print(f"Model loaded from epoch {checkpoint['epoch']}")

    def _run(self, z, batch_size=32):
        """Run the generator in batches and return images in [0, 1]"""
        with torch.no_grad():
            images = torch.cat([self.generator(part, self.truncation, self.w_mean)
                                for part in z.split(batch_size)])
        return (images + 1) / 2

    def generate_random(self, num_images=64, seed=None):
        """Generate random images"""
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        
        return self._run(torch.randn(num_images, self.latent_dim, device=self.device))
    
    def generate_from_latent(self, latent_vectors):
        """Generate images from specific latent vectors"""
        latent_vectors = torch.as_tensor(latent_vectors, dtype=torch.float32)
        return self._run(latent_vectors.to(self.device))

    def interpolate(self, num_steps=10, num_interpolations=5, seed=None):
        """Generate interpolations between random latent vectors"""
        if seed is not None:
            torch.manual_seed(seed)
        
        latents = []
        for _ in range(num_interpolations):
            z1 = torch.randn(1, self.latent_dim, device=self.device)
            z2 = torch.randn(1, self.latent_dim, device=self.device)
            for alpha in np.linspace(0, 1, num_steps):
                latents.append((1 - float(alpha)) * z1 + float(alpha) * z2)
        return self._run(torch.cat(latents))

    def save_images(self, images, output_path, nrow=8):
        """Save images as a grid"""
        grid = make_grid(images, nrow=nrow, normalize=False, padding=2)
        save_image(grid, output_path)
        print(f"Saved {len(images)} images to {output_path}")
    
    def save_individual_images(self, images, output_dir, prefix='generated'):
        """Save each image individually"""
        os.makedirs(output_dir, exist_ok=True)
        
        for i, img in enumerate(images):
            path = os.path.join(output_dir, f'{prefix}_{i:04d}.png')
            save_image(img, path)
        
        print(f"Saved {len(images)} individual images to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Generate images with a trained generator')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to checkpoint file')
    parser.add_argument('--output', type=str, default='generated_samples',
                       help='Output directory')
    parser.add_argument('--num_images', type=int, default=64,
                       help='Number of images to generate')
    parser.add_argument('--mode', type=str, default='random',
                       choices=['random', 'interpolate', 'both'],
                       help='Generation mode')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed for reproducibility')
    parser.add_argument('--save_individual', action='store_true',
                       help='Save images individually (not just grid)')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda/cpu)')
    
    parser.add_argument('--truncation', type=float, default=0.8,
                       help='1.0 = most varied, lower = cleaner but more alike')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Initialize generator
    gen = ImageGenerator(args.checkpoint, device=args.device, truncation=args.truncation)
    
    # Generate random images
    if args.mode in ['random', 'both']:
        print(f"\nGenerating {args.num_images} random images...")
        images = gen.generate_random(args.num_images, seed=args.seed)
        
        # Save grid
        grid_path = os.path.join(args.output, 'random_samples_grid.png')
        gen.save_images(images, grid_path, nrow=8)
        
        # Save individual if requested
        if args.save_individual:
            individual_dir = os.path.join(args.output, 'random_samples')
            gen.save_individual_images(images, individual_dir)
    
    # Generate interpolations
    if args.mode in ['interpolate', 'both']:
        print(f"\nGenerating interpolations...")
        images = gen.interpolate(num_steps=10, num_interpolations=5, seed=args.seed)
        
        # Save grid
        grid_path = os.path.join(args.output, 'interpolations_grid.png')
        gen.save_images(images, grid_path, nrow=10)
        
        # Save individual if requested
        if args.save_individual:
            individual_dir = os.path.join(args.output, 'interpolations')
            gen.save_individual_images(images, individual_dir)
    
    print("\nGeneration complete!")


if __name__ == '__main__':
    main()
