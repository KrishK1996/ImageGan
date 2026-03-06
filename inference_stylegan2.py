"""
StyleGAN2 Inference Script
Generate high-quality images from trained model
"""

import torch
import torch.nn as nn
from torchvision.utils import save_image, make_grid
import numpy as np
from pathlib import Path
import argparse
import os
import sys

# Import generator architecture
sys.path.append(os.path.dirname(__file__))
from train_stylegan2 import Generator, EMA


class ImageGenerator:
    """Wrapper for generating images with trained StyleGAN2"""
    
    def __init__(self, checkpoint_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        config = checkpoint['config']
        
        # Initialize generator
        self.generator = Generator(
            latent_dim=config.get('latent_dim', 512),
            image_size=config.get('image_size', 128),
            channels=config.get('num_channels', 3)
        ).to(self.device)
        
        # Load EMA weights (better quality)
        if 'g_ema_shadow' in checkpoint:
            print("Loading EMA generator weights...")
            ema = EMA(self.generator)
            ema.shadow = checkpoint['g_ema_shadow']
            ema.apply_shadow()
        else:
            print("Loading regular generator weights...")
            self.generator.load_state_dict(checkpoint['generator'])
        
        self.generator.eval()
        self.latent_dim = config.get('latent_dim', 512)
        
        print(f"Model loaded from epoch {checkpoint['epoch']}")
    
    def generate_random(self, num_images=64, seed=None):
        """Generate random images"""
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        
        with torch.no_grad():
            z = torch.randn(num_images, self.latent_dim, device=self.device)
            images = self.generator(z)
            # Denormalize from [-1, 1] to [0, 1]
            images = (images + 1) / 2
        
        return images
    
    def generate_from_latent(self, latent_vectors):
        """Generate images from specific latent vectors"""
        with torch.no_grad():
            if not isinstance(latent_vectors, torch.Tensor):
                latent_vectors = torch.tensor(latent_vectors, dtype=torch.float32)
            
            latent_vectors = latent_vectors.to(self.device)
            images = self.generator(latent_vectors)
            images = (images + 1) / 2
        
        return images
    
    def interpolate(self, num_steps=10, num_interpolations=5, seed=None):
        """Generate interpolations between random latent vectors"""
        if seed is not None:
            torch.manual_seed(seed)
        
        all_images = []
        
        with torch.no_grad():
            for _ in range(num_interpolations):
                # Sample two random latent vectors
                z1 = torch.randn(1, self.latent_dim, device=self.device)
                z2 = torch.randn(1, self.latent_dim, device=self.device)
                
                # Interpolate
                for alpha in np.linspace(0, 1, num_steps):
                    z_interp = (1 - alpha) * z1 + alpha * z2
                    img = self.generator(z_interp)
                    img = (img + 1) / 2
                    all_images.append(img)
        
        return torch.cat(all_images, dim=0)
    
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
    parser = argparse.ArgumentParser(description='Generate images with trained StyleGAN2')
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
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Initialize generator
    gen = ImageGenerator(args.checkpoint, device=args.device)
    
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
    # Example usage without command line args (for Colab)
    if 'ipykernel' in sys.modules:
        # Running in Jupyter/Colab
        checkpoint_path = "/content/drive/MyDrive/StyleGAN2_Checkpoints/checkpoint_epoch_100.pt"
        output_dir = "/content/drive/MyDrive/StyleGAN2_Output/inference_results"
        
        if os.path.exists(checkpoint_path):
            gen = ImageGenerator(checkpoint_path)
            
            # Generate random samples
            print("Generating random samples...")
            images = gen.generate_random(num_images=64, seed=42)
            gen.save_images(images, os.path.join(output_dir, 'random_grid.png'))
            
            # Generate interpolations
            print("Generating interpolations...")
            interp_images = gen.interpolate(num_steps=10, num_interpolations=5)
            gen.save_images(interp_images, os.path.join(output_dir, 'interpolation_grid.png'), nrow=10)
            
            print("Done! Check output directory.")
        else:
            print(f"Checkpoint not found: {checkpoint_path}")
            print("Please update the path or run training first.")
    else:
        # Running from command line
        main()
