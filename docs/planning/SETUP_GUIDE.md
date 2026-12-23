> **Early planning notes, kept for reference.** Quality levels, FID scores, timings and example experiments below are estimates written before training, not measured results. Commands may be out of date. See the [main README](../../README.md) for the current steps and real results.

# StyleGAN2 Project Setup Guide

Complete workflow from dataset preparation to final deployment.

---

## 📋 Table of Contents

1. [Environment Setup](#environment-setup)
2. [Dataset Preparation](#dataset-preparation)
3. [Training Workflow](#training-workflow)
4. [Inference & Testing](#inference--testing)
5. [Evaluation](#evaluation)
6. [Deployment](#deployment)

---

## 🔧 Environment Setup

### On Your Laptop (ASUS Vivobook with Snapdragon X)

**Purpose**: Dataset storage, preprocessing, and local inference

#### Install Python & Dependencies

```bash
# Check Python version (requires 3.8+)
python --version

# Create virtual environment
python -m venv stylegan_env

# Activate (Windows)
stylegan_env\Scripts\activate

# Activate (Linux/Mac)
source stylegan_env/bin/activate

# Install dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install pillow numpy tqdm matplotlib
```

**Note**: Your Snapdragon NPU won't accelerate PyTorch directly, but the CPU is fine for inference and preprocessing.

### On Google Colab (Primary Training Environment)

**Purpose**: GPU-accelerated training

```python
# In Colab notebook
!nvidia-smi  # Check GPU (should show T4)

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Install packages (most are pre-installed)
!pip install pytorch-fid  # Only if computing FID
```

---

## 📁 Dataset Preparation

### Step 1: Download WikiArt Dataset

**Option A: Manual Download**
1. Visit [WikiArt.org](https://www.wikiart.org/)
2. Use scripts like [this](https://github.com/lucasdavid/wikiart) to scrape images
3. Organize by style/artist

**Option B: Kaggle Dataset**
1. Go to [WikiArt Dataset on Kaggle](https://www.kaggle.com/datasets/ipythonx/wikiart-gangogh-creating-art-gan)
2. Download (~30GB compressed)
3. Extract to local folder

### Step 2: Organize Dataset Structure

Expected structure:
```
WikiArt/
├── Abstract_Expressionism/
│   ├── jackson-pollock_number-1-1950.jpg
│   ├── mark-rothko_no-61-1953.jpg
│   └── ...
├── Baroque/
│   ├── rembrandt_the-night-watch.jpg
│   └── ...
├── Cubism/
│   ├── pablo-picasso_guernica.jpg
│   └── ...
└── ... (27 styles total)
```

**Verification Script** (run on laptop):

```python
import os
from pathlib import Path

dataset_path = "path/to/WikiArt"
extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']

total_images = 0
styles = {}

for style_dir in Path(dataset_path).iterdir():
    if style_dir.is_dir():
        count = sum(1 for f in style_dir.iterdir() 
                   if f.suffix in extensions)
        if count > 0:
            styles[style_dir.name] = count
            total_images += count

print(f"Total images: {total_images:,}")
print(f"Number of styles: {len(styles)}")
print("\nTop 10 styles:")
for style, count in sorted(styles.items(), key=lambda x: -x[1])[:10]:
    print(f"  {style}: {count:,} images")
```

### Step 3: Upload to Google Drive

**Recommended Method**: Use Google Drive Desktop App

1. Install [Google Drive for Desktop](https://www.google.com/drive/download/)
2. Move `WikiArt/` folder to `Google Drive/My Drive/`
3. Wait for sync (may take hours for large datasets)

**Alternative**: Command-line upload (faster)

```bash
# Install rclone
# Windows: Download from https://rclone.org/downloads/
# Linux: sudo apt install rclone

# Configure Google Drive
rclone config

# Upload dataset
rclone copy WikiArt/ "gdrive:WikiArt" -P --transfers 8
```

### Step 4: Verify Upload in Colab

```python
# In Colab
import os
from pathlib import Path

dataset_path = "/content/drive/MyDrive/WikiArt"

if os.path.exists(dataset_path):
    image_count = sum(1 for _ in Path(dataset_path).rglob('*.jpg'))
    print(f"✓ Dataset found: {image_count:,} images")
else:
    print("✗ Dataset not found. Please check path.")
```

---

## 🚀 Training Workflow

### Training on Google Colab

#### 1. Open Colab Notebook

**Option A**: Upload `StyleGAN2_Training.ipynb`
- Go to [Google Colab](https://colab.research.google.com/)
- Upload notebook file
- Enable GPU: Runtime > Change runtime type > T4 GPU

**Option B**: Create new notebook and upload `.py` files
- Create new notebook
- Upload `train_stylegan2.py` via file panel
- Run cells below

#### 2. Setup Environment

```python
# Mount Drive
from google.colab import drive
drive.mount('/content/drive')

# Upload training script (if not in Drive)
from google.colab import files
uploaded = files.upload()  # Upload train_stylegan2.py
```

#### 3. Configure Training

```python
from train_stylegan2 import Config

# Dataset location
Config.dataset_path = "/content/drive/MyDrive/WikiArt"

# Output directories
Config.output_dir = "/content/drive/MyDrive/StyleGAN2_Output"
Config.checkpoint_dir = "/content/drive/MyDrive/StyleGAN2_Checkpoints"

# Training parameters
Config.image_size = 128      # Start with 128x128
Config.batch_size = 16       # Optimal for T4 (16GB)
Config.num_epochs = 100      # Adjust based on quality

# Advanced settings (usually keep default)
Config.lr_g = 0.002
Config.lr_d = 0.002
Config.r1_gamma = 10.0
Config.save_interval = 5
Config.checkpoint_interval = 10
```

#### 4. Start Training

```python
from train_stylegan2 import train

# This will run for ~4-8 hours
train()
```

#### 5. Monitor Progress

```python
# View latest sample
from IPython.display import Image
import glob

samples = sorted(glob.glob(f"{Config.output_dir}/samples_*.png"))
if samples:
    display(Image(samples[-1]))
```

### Training Strategy

**Recommended Approach** (for best results with limited time):

1. **Phase 1: Quick Test (30 min)**
   - `image_size = 64`
   - `num_epochs = 10`
   - Verify everything works

2. **Phase 2: Medium Quality (4 hours)**
   - `image_size = 128`
   - `num_epochs = 100`
   - Get baseline results

3. **Phase 3: High Quality (16+ hours)**
   - `image_size = 128` or `256`
   - `num_epochs = 200-500`
   - Final production model

**Handling Interruptions**:

If Colab disconnects:
```python
# Resume from checkpoint
Config.resume_from = "/content/drive/MyDrive/StyleGAN2_Checkpoints/checkpoint_epoch_50.pt"
train()
```

---

## 🎨 Inference & Testing

### On Google Colab (After Training)

```python
from inference_stylegan2 import ImageGenerator
import matplotlib.pyplot as plt
from torchvision.utils import make_grid

# Load model
checkpoint = "/content/drive/MyDrive/StyleGAN2_Checkpoints/checkpoint_epoch_100.pt"
gen = ImageGenerator(checkpoint)

# Generate images
images = gen.generate_random(num_images=64, seed=42)

# Display
grid = make_grid(images, nrow=8)
plt.figure(figsize=(15, 15))
plt.imshow(grid.permute(1, 2, 0).cpu())
plt.axis('off')
plt.show()

# Save
gen.save_images(images, "/content/drive/MyDrive/final_results.png")
```

### On Your Laptop (Local Inference)

After downloading checkpoint from Google Drive:

```bash
# Activate environment
source stylegan_env/bin/activate  # or Windows equivalent

# Generate images (CPU)
python local_inference.py \
    --checkpoint downloaded_checkpoint.pt \
    --num_images 25 \
    --output_dir laptop_generated \
    --device cpu \
    --save_individual
```

**Expected Performance**:
- CPU generation: ~2-5 seconds per image
- Results identical to GPU (just slower)

---

## 📊 Evaluation

### Compute FID Score

**In Colab**:

```python
# Install pytorch-fid
!pip install pytorch-fid

# Generate 1000 images for FID
from inference_stylegan2 import ImageGenerator

gen = ImageGenerator("checkpoint.pt")
output_dir = "/content/fid_generated"

for i in range(0, 1000, 64):
    batch_size = min(64, 1000 - i)
    images = gen.generate_random(batch_size)
    gen.save_individual_images(images, output_dir, prefix=f'img_{i}')

# Compute FID
!python -m pytorch_fid /content/drive/MyDrive/WikiArt /content/fid_generated
```

**Interpretation**:
- FID < 30: Excellent quality
- FID 30-50: Good quality
- FID > 50: Needs more training

### Visual Quality Checklist

**For Resume/Portfolio**:
- [ ] Sharp edges (not blurry)
- [ ] Diverse outputs (many different images)
- [ ] No obvious artifacts
- [ ] Recognizable art styles
- [ ] Smooth interpolations

### Create Comparison Grid

```python
# Show progression over training
import matplotlib.pyplot as plt
from PIL import Image

epochs = [20, 40, 60, 80, 100]
fig, axes = plt.subplots(1, len(epochs), figsize=(20, 5))

for i, epoch in enumerate(epochs):
    path = f"{Config.output_dir}/samples_epoch_{epoch}.png"
    if os.path.exists(path):
        img = Image.open(path)
        axes[i].imshow(img)
        axes[i].set_title(f'Epoch {epoch}')
        axes[i].axis('off')

plt.tight_layout()
plt.savefig('training_progression.png', dpi=300, bbox_inches='tight')
plt.show()
```

---

## 🚢 Deployment (Optional)

### Create Gradio Demo

```python
# demo.py
import gradio as gr
from inference_stylegan2 import ImageGenerator
import torch
import numpy as np

# Load model
gen = ImageGenerator("checkpoint.pt", device='cpu')

def generate(num_images, seed):
    images = gen.generate_random(num_images, seed=seed)
    # Convert to list of PIL images
    pil_images = []
    for img in images:
        img_np = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        pil_images.append(Image.fromarray(img_np))
    return pil_images

iface = gr.Interface(
    fn=generate,
    inputs=[
        gr.Slider(1, 16, value=4, step=1, label="Number of Images"),
        gr.Number(value=42, label="Random Seed")
    ],
    outputs=gr.Gallery(label="Generated Art"),
    title="StyleGAN2 Art Generator",
    description="Generate artistic images using trained StyleGAN2 model"
)

iface.launch()
```

### Export Model for Production

```python
# Convert to TorchScript for faster inference
import torch

gen = ImageGenerator("checkpoint.pt")
gen.generator.eval()

# Trace model
example_input = torch.randn(1, 512)
traced_model = torch.jit.trace(gen.generator, example_input)

# Save
torch.jit.save(traced_model, "stylegan2_traced.pt")
```

---

## 📝 Documentation for Resume

### Project Summary Template

**Title**: High-Quality Artistic Image Generation with StyleGAN2-ADA

**Duration**: [X weeks/months]

**Objective**: Implemented state-of-the-art GAN architecture to generate photorealistic art images, achieving [FID score] on WikiArt dataset.

**Technical Stack**:
- PyTorch 2.0
- StyleGAN2-ADA architecture
- Google Colab T4 GPU
- WikiArt dataset (80k images)

**Key Achievements**:
- Implemented full StyleGAN2 from research paper (24M parameters)
- Integrated R1 regularization, EMA, and mixed precision training
- Achieved stable training with <1% mode collapse
- Generated [X] high-quality 128×128 images
- FID score: [X.XX]

**Code**: [GitHub link]

---

## 🔍 Troubleshooting

### Common Issues & Solutions

#### Dataset Not Found
```python
# Check if path exists
import os
print(os.path.exists("/content/drive/MyDrive/WikiArt"))

# List directory
!ls "/content/drive/MyDrive"
```

#### Colab Disconnects During Training
- Use checkpointing (automatic)
- Resume: `Config.resume_from = "checkpoint_epoch_X.pt"`
- Consider Colab Pro for longer runtime

#### Out of Memory
```python
Config.batch_size = 8  # Reduce
Config.image_size = 64  # Smaller resolution
```

#### Poor Quality Results
- Train longer (200+ epochs)
- Use more data
- Check FID score to quantify

---

## 📞 Support

If you encounter issues:

1. Check error messages carefully
2. Verify dataset path and format
3. Ensure GPU is enabled in Colab
4. Review hyperparameters
5. Check available disk space in Drive

---

**Ready to Start?**

1. ✅ Download WikiArt dataset
2. ✅ Upload to Google Drive
3. ✅ Open Colab notebook
4. ✅ Configure paths
5. ✅ Start training
6. ✅ Monitor results
7. ✅ Generate images
8. ✅ Evaluate quality
9. ✅ Document for resume

Good luck with your project! 🚀
