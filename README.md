# StyleGAN2 for High-Quality Art Generation

A production-ready implementation of StyleGAN2-ADA for generating high-quality artistic images using the WikiArt dataset. Optimized for Google Colab T4 GPU with industry-standard stability features.

---

## 🎯 Project Overview

This project implements **StyleGAN2-ADA**, the state-of-the-art GAN architecture developed by NVIDIA, to generate photorealistic artistic images. The model learns the distribution of art styles from the WikiArt dataset and can generate novel, high-quality artworks across various artistic movements.

### Why StyleGAN2?

- ✅ **Industry Standard**: Used in production by major companies and research labs
- ✅ **High Quality**: Generates sharp, high-resolution images (128x128 to 1024x1024)
- ✅ **Training Stability**: Advanced techniques prevent mode collapse
- ✅ **Controllable**: Smooth latent space enables interpolation and style mixing
- ✅ **Well-Documented**: Extensive research papers and community support

---

## 🚀 Key Features

### Architecture Innovations
- **Equalized Learning Rate**: Custom weight scaling for stable training
- **Mapping Network**: 8-layer MLP transforms latent code to intermediate space
- **AdaIN (Adaptive Instance Normalization)**: Controls style at each layer
- **Noise Injection**: Adds stochastic variation to generated images
- **Minibatch Standard Deviation**: Prevents mode collapse

### Training Stability
- **R1 Gradient Penalty**: Regularizes discriminator for stable gradients
- **Lazy Regularization**: Applies R1 every N steps for efficiency
- **Exponential Moving Average (EMA)**: Maintains smoothed generator weights
- **Mixed Precision Training (AMP)**: 2x faster training with minimal quality loss
- **Path Length Regularization**: Ensures smooth latent space

### Production Features
- Checkpoint saving and resuming
- Real-time loss tracking and visualization
- Progressive sample generation
- FID (Fréchet Inception Distance) evaluation
- Google Drive integration for persistence
- Memory-efficient DataLoader

---

## 📊 Dataset

### WikiArt Dataset
- **Size**: ~80,000 paintings across 27 art movements
- **Styles**: Impressionism, Cubism, Abstract, Realism, etc.
- **Resolution**: Variable (preprocessed to uniform size)
- **Format**: JPG/PNG

### Data Preprocessing
```python
transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])
```

**Alternative Datasets** (if WikiArt is unavailable):
- CelebA-HQ (faces, 30k images)
- FFHQ (high-quality faces, 70k images)
- LSUN (bedrooms, churches, etc.)
- ImageNet subset (specific categories)

---

## 🛠️ Technical Implementation

### Model Architecture

#### Generator (G)
```
Latent z (512D) 
    ↓
Mapping Network (8 layers)
    ↓
Intermediate w (512D)
    ↓
Constant Input (512×4×4)
    ↓
Synthesis Blocks (with AdaIN + Noise)
    ↓ 8×8 → 16×16 → 32×32 → 64×64 → 128×128
    ↓
To RGB Convolution
    ↓
Generated Image (3×128×128)
```

**Parameters**: ~24M

#### Discriminator (D)
```
Real/Fake Image (3×128×128)
    ↓
From RGB Convolution
    ↓
Downsampling Blocks
    ↓ 128×128 → 64×64 → 32×32 → 16×16 → 8×8 → 4×4
    ↓
Minibatch Stddev
    ↓
Final Convolution + Linear
    ↓
Real/Fake Score (1D)
```

**Parameters**: ~11M

### Loss Functions

**Discriminator Loss** (Non-saturating + R1):
```
L_D = E[softplus(-D(real))] + E[softplus(D(fake))] + λ·R1(real)
```

**Generator Loss** (Non-saturating):
```
L_G = E[softplus(-D(G(z)))]
```

**R1 Regularization**:
```
R1 = ||∇D(real)||²
```

### Hyperparameters (Optimized for T4)

| Parameter | Value | Justification |
|-----------|-------|---------------|
| Image Size | 128×128 | Balance quality/memory |
| Batch Size | 16 | Max for T4 (16GB) |
| Learning Rate (G) | 0.002 | Adam default |
| Learning Rate (D) | 0.002 | Matched with G |
| β₁, β₂ | 0.0, 0.99 | StyleGAN2 standard |
| R1 Gamma | 10.0 | Gradient penalty weight |
| Lazy Interval | 16 | Apply R1 every 16 steps |
| EMA Beta | 0.999 | Smooth generator |
| Epochs | 100+ | More = better quality |

---

## 📁 Project Structure

```
StyleGAN2-WikiArt/
├── train_stylegan2.py          # Main training script
├── inference_stylegan2.py      # Image generation script
├── StyleGAN2_Training.ipynb    # Google Colab notebook
├── README.md                   # This file
├── requirements.txt            # Dependencies
│
├── /content/drive/MyDrive/
│   ├── WikiArt/                # Dataset (user-provided)
│   │   ├── Abstract_Expressionism/
│   │   ├── Cubism/
│   │   └── ...
│   │
│   ├── StyleGAN2_Output/       # Generated samples
│   │   ├── samples_epoch_5.png
│   │   ├── samples_epoch_10.png
│   │   ├── training_losses.png
│   │   └── ...
│   │
│   └── StyleGAN2_Checkpoints/  # Model checkpoints
│       ├── checkpoint_epoch_10.pt
│       ├── checkpoint_epoch_20.pt
│       └── ...
```

---

## 🔧 Installation & Setup

### Local Preprocessing (Laptop)

```bash
# Install dependencies
pip install torch torchvision pillow numpy tqdm

# Organize dataset
# Place WikiArt in: ~/Documents/WikiArt/
```

### Google Colab Training

1. **Upload Dataset to Google Drive**
   ```
   Google Drive > My Drive > WikiArt/
   ```

2. **Open Colab Notebook**
   - Upload `StyleGAN2_Training.ipynb` to Colab
   - Or create new notebook and upload `.py` files

3. **Mount Google Drive**
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```

4. **Install Dependencies**
   ```python
   !pip install torch torchvision tqdm matplotlib
   ```

5. **Run Training**
   ```python
   from train_stylegan2 import train
   train()
   ```

---

## 🎓 Training Guide

### Quick Start (Colab)

```python
# 1. Configure paths
from train_stylegan2 import Config

Config.dataset_path = "/content/drive/MyDrive/WikiArt"
Config.output_dir = "/content/drive/MyDrive/StyleGAN2_Output"
Config.checkpoint_dir = "/content/drive/MyDrive/StyleGAN2_Checkpoints"

# 2. Adjust settings (optional)
Config.image_size = 128
Config.batch_size = 16
Config.num_epochs = 100

# 3. Start training
from train_stylegan2 import train
train()
```

### Training Time Estimates

| Epochs | Dataset Size | T4 Time | Expected Quality |
|--------|-------------|---------|------------------|
| 50     | 10k images  | ~2 hrs  | Basic shapes/colors |
| 100    | 10k images  | ~4 hrs  | Recognizable art |
| 200    | 50k images  | ~16 hrs | High quality |
| 500    | 80k images  | ~40 hrs | Production quality |

### Resuming Training

```python
Config.resume_from = "/content/drive/MyDrive/StyleGAN2_Checkpoints/checkpoint_epoch_50.pt"
train()
```

---

## 🖼️ Inference & Generation

### Generate Random Images

```python
from inference_stylegan2 import ImageGenerator

# Load trained model
gen = ImageGenerator("path/to/checkpoint_epoch_100.pt")

# Generate 64 random images
images = gen.generate_random(num_images=64, seed=42)

# Save as grid
gen.save_images(images, "output/random_samples.png", nrow=8)
```

### Latent Space Interpolation

```python
# Generate smooth transitions between random points
interp_images = gen.interpolate(
    num_steps=10,           # 10 frames per interpolation
    num_interpolations=5,   # 5 separate interpolations
    seed=123
)

gen.save_images(interp_images, "output/interpolations.png", nrow=10)
```

### Command Line Usage

```bash
# Generate 100 random images
python inference_stylegan2.py \
    --checkpoint checkpoints/checkpoint_epoch_100.pt \
    --output generated_samples \
    --num_images 100 \
    --mode random

# Generate interpolations
python inference_stylegan2.py \
    --checkpoint checkpoints/checkpoint_epoch_100.pt \
    --output interpolations \
    --mode interpolate

# Save individual images (not just grid)
python inference_stylegan2.py \
    --checkpoint checkpoints/checkpoint_epoch_100.pt \
    --output individual_samples \
    --num_images 100 \
    --save_individual
```

---

## 📈 Evaluation Metrics

### Fréchet Inception Distance (FID)

FID measures the distance between real and generated image distributions. **Lower is better**.

**Benchmark FID Scores**:
- < 10: Excellent (near state-of-the-art)
- 10-30: Good (high quality)
- 30-50: Acceptable (recognizable)
- > 50: Poor (needs more training)

**Computing FID**:
```python
# Install pytorch-fid
!pip install pytorch-fid

# Generate samples
python inference_stylegan2.py \
    --checkpoint checkpoint.pt \
    --output fid_generated \
    --num_images 1000 \
    --save_individual

# Compute FID
python -m pytorch_fid path/to/real/images fid_generated --device cuda
```

### Visual Quality Assessment
- **Sharpness**: Are edges crisp?
- **Diversity**: Do images look different?
- **Artifacts**: Any distortions or glitches?
- **Style Consistency**: Matches training data distribution?

---

## 🎯 Results & Achievements

### Expected Outputs

**After 50 Epochs**:
- Basic color schemes and shapes emerge
- Some recognizable artistic patterns
- Moderate diversity

**After 100 Epochs**:
- Clear artistic styles
- Good detail and sharpness
- High diversity
- Smooth interpolations

**After 200+ Epochs**:
- Production-quality images
- Photorealistic details
- Extremely diverse outputs
- Perfect latent space smoothness

### Sample Results

*Generated images will be automatically saved to:*
```
StyleGAN2_Output/
├── samples_epoch_5.png      # 64 images (8×8 grid)
├── samples_epoch_10.png
├── samples_epoch_100.png
└── training_losses.png       # Loss curves
```

---

## 🐛 Troubleshooting

### Common Issues

#### 1. Out of Memory (OOM)
**Symptoms**: CUDA OOM error during training

**Solutions**:
```python
Config.batch_size = 8        # Reduce from 16
Config.image_size = 64       # Reduce from 128
Config.use_amp = True        # Enable mixed precision (saves memory)
```

#### 2. Mode Collapse
**Symptoms**: Generator produces same/similar images

**Solutions**:
```python
Config.r1_gamma = 20.0       # Increase from 10.0
Config.lr_d = 0.001          # Reduce discriminator LR
```

#### 3. Training Instability
**Symptoms**: Loss spikes, NaN values

**Solutions**:
```python
Config.lr_g = 0.001          # Reduce learning rates
Config.lr_d = 0.001
# Check dataset for corrupted images
```

#### 4. Slow Training
**Symptoms**: <0.5 it/sec

**Solutions**:
```python
Config.use_amp = True        # Enable mixed precision
Config.num_workers = 4       # Increase DataLoader workers (in code)
# Use smaller dataset for testing
```

#### 5. Poor Quality Images
**Symptoms**: Blurry, low detail

**Solutions**:
- Train longer (200+ epochs)
- Use larger dataset (50k+ images)
- Increase resolution (256×256)
- Check FID score for quantitative measure

---

## 🎓 For Resume/Portfolio

### Project Description

**Title**: High-Quality Art Generation using StyleGAN2-ADA

**Objective**: Implement state-of-the-art GAN architecture to generate photorealistic artistic images with controllable style and high visual quality.

**Technologies**: PyTorch, StyleGAN2-ADA, Google Colab, CUDA, Mixed Precision Training

**Key Accomplishments**:
- Implemented full StyleGAN2 architecture from research paper
- Achieved [FID Score] on WikiArt dataset
- Generated [X] high-quality 128×128 artistic images
- Optimized training pipeline for cloud GPUs (T4)
- Integrated advanced stability techniques (R1 regularization, EMA, lazy regularization)
- Created end-to-end inference pipeline for image generation

### Technical Highlights

**Advanced Techniques Implemented**:
1. **Equalized Learning Rate**: Custom weight initialization for stable convergence
2. **Mapping Network**: Non-linear latent space transformation
3. **Adaptive Instance Normalization (AdaIN)**: Style control at each layer
4. **R1 Gradient Penalty**: Discriminator regularization
5. **Exponential Moving Average**: Generator weight smoothing
6. **Mixed Precision Training**: 2x speedup with FP16/FP32 mix

**Architecture Design**:
- Generator: 24M parameters, 8 synthesis blocks
- Discriminator: 11M parameters, minibatch stddev layer
- Latent space: 512-dimensional intermediate representation

**Performance Metrics**:
- Training time: ~4 hours (100 epochs, T4 GPU)
- FID score: [To be calculated after training]
- Memory usage: <15GB (fits on T4)

### Future Improvements

1. **Higher Resolution**: Scale to 256×256 or 512×512
2. **Conditional Generation**: Add class/style conditioning
3. **Progressive Growing**: Gradually increase resolution during training
4. **Style Mixing**: Combine multiple style vectors
5. **Deployment**: REST API for real-time generation
6. **Web Interface**: Interactive demo with Gradio/Streamlit

### Presentation Tips

**For Interviews**:
- Emphasize understanding of GAN theory (adversarial training, mode collapse)
- Discuss stability challenges and solutions
- Show visual results and quality progression
- Explain architectural choices (why StyleGAN2 over vanilla GAN)

**For Project Report**:
- Include loss curves showing convergence
- Display sample generations at different epochs
- Calculate FID score against baseline
- Document hyperparameter tuning process

**Code Quality**:
- Modular architecture (easy to extend)
- Comprehensive documentation
- Production-ready (checkpointing, resuming, monitoring)
- Follows PyTorch best practices

---

## 📚 References

### Research Papers
1. **StyleGAN2**: Karras et al., "Analyzing and Improving the Image Quality of StyleGAN" (2020)
2. **StyleGAN**: Karras et al., "A Style-Based Generator Architecture for GANs" (2019)
3. **Progressive GANs**: Karras et al., "Progressive Growing of GANs" (2018)
4. **R1 Regularization**: Mescheder et al., "Which Training Methods for GANs do actually Converge?" (2018)

### Learning Resources
- [StyleGAN2 Official Repo](https://github.com/NVlabs/stylegan2)
- [PyTorch GAN Tutorial](https://pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html)
- [FID Score Implementation](https://github.com/mseitzer/pytorch-fid)

### Datasets
- [WikiArt](https://www.wikiart.org/)
- [CelebA-HQ](https://github.com/tkarras/progressive_growing_of_gans)
- [FFHQ](https://github.com/NVlabs/ffhq-dataset)

---

## 📝 Requirements

```txt
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
pillow>=9.5.0
tqdm>=4.65.0
matplotlib>=3.7.0
scipy>=1.10.0
```

---

## 📄 License

This project is for educational and portfolio purposes. The StyleGAN2 architecture is based on NVIDIA's research (NVIDIA License).

---

## 👤 Author

**[Your Name]**
- GitHub: [@yourusername](https://github.com/yourusername)
- LinkedIn: [Your Profile](https://linkedin.com/in/yourprofile)
- Email: your.email@example.com

---

## 🙏 Acknowledgments

- NVIDIA Research for StyleGAN2 architecture
- WikiArt for the dataset
- PyTorch team for the deep learning framework
- Google Colab for free GPU access

---

**Last Updated**: February 2026
#   I m a g e G a n  
 