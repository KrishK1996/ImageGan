"""
Local Inference Demo - For Laptop Testing
Generate images using trained StyleGAN2 model on local machine (CPU)
"""

import torch
import numpy as np
from PIL import Image
import os
import argparse

# Import generator from training script
from train_stylegan2 import load_generator


def load_model(checkpoint_path, device='cpu'):
    """Load trained generator model"""
    print(f"Loading model from: {checkpoint_path}")
    print(f"Using device: {device}")
    
    generator, checkpoint = load_generator(checkpoint_path, device)
    print(f"Model loaded successfully (epoch {checkpoint['epoch']})")
    return generator, checkpoint['config']


def generate_images(generator, num_images=16, latent_dim=512, device='cpu', seed=None):
    """Generate random images"""
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    
    print(f"Generating {num_images} images...")
    
    with torch.no_grad():
        # Generate latent vectors
        z = torch.randn(num_images, latent_dim, device=device)
        
        # Generate images
        images = generator(z)
        
        # Denormalize from [-1, 1] to [0, 1]
        images = (images + 1) / 2
        
        # Clamp to valid range
        images = torch.clamp(images, 0, 1)
    
    return images


def save_grid(images, output_path, nrow=4):
    """Save images as a grid"""
    from torchvision.utils import make_grid
    
    grid = make_grid(images, nrow=nrow, padding=2)
    
    # Convert to PIL Image
    grid_np = grid.permute(1, 2, 0).cpu().numpy()
    grid_np = (grid_np * 255).astype(np.uint8)
    
    img = Image.fromarray(grid_np)
    img.save(output_path)
    print(f"Saved grid to: {output_path}")


def save_individual(images, output_dir, prefix='img'):
    """Save individual images"""
    os.makedirs(output_dir, exist_ok=True)
    
    for i, img_tensor in enumerate(images):
        # Convert to PIL
        img_np = img_tensor.permute(1, 2, 0).cpu().numpy()
        img_np = (img_np * 255).astype(np.uint8)
        
        img = Image.fromarray(img_np)
        path = os.path.join(output_dir, f'{prefix}_{i:04d}.png')
        img.save(path)
    
    print(f"Saved {len(images)} individual images to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Generate images with StyleGAN2 (local CPU)')
    parser.add_argument('--checkpoint', type=str, default='models/generator_ema.pt',
                       help='Path to checkpoint file')
    parser.add_argument('--output_dir', type=str, default='local_generated',
                       help='Output directory for images')
    parser.add_argument('--num_images', type=int, default=16,
                       help='Number of images to generate')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--device', type=str, default='cpu',
                       choices=['cpu', 'cuda'],
                       help='Device to use (cpu or cuda)')
    parser.add_argument('--save_individual', action='store_true',
                       help='Save images individually (not just grid)')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Check if checkpoint exists
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint not found at {args.checkpoint}")
        return
    
    # Determine device
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("Warning: CUDA not available, using CPU")
        device = 'cpu'
    
    # Load model
    generator, config = load_model(args.checkpoint, device=device)
    latent_dim = config.get('latent_dim', 512)
    
    # Generate images
    print("\nGenerating images (this may take a few seconds on CPU)...")
    images = generate_images(
        generator,
        num_images=args.num_images,
        latent_dim=latent_dim,
        device=device,
        seed=args.seed
    )
    
    # Save grid
    grid_path = os.path.join(args.output_dir, 'generated_grid.png')
    nrow = int(np.sqrt(args.num_images))
    save_grid(images, grid_path, nrow=nrow)
    
    # Save individual images if requested
    if args.save_individual:
        individual_dir = os.path.join(args.output_dir, 'individual')
        save_individual(images, individual_dir)
    
    print("\nGeneration complete!")
    print(f"Check output at: {os.path.abspath(args.output_dir)}")


if __name__ == '__main__':
    main()
