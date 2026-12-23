> **Early planning notes, kept for reference.** Quality levels, FID scores, timings and example experiments below are estimates written before training, not measured results. Commands may be out of date. See the [main README](../../README.md) for the current steps and real results.

# StyleGAN2 Hyperparameter Tuning Guide

Comprehensive guide to understanding and optimizing hyperparameters for your specific use case.

---

## 📋 Quick Reference Table

| Parameter | Default | Range | Effect | When to Change |
|-----------|---------|-------|--------|----------------|
| **image_size** | 128 | 64-512 | Output resolution | Higher for detail, lower for speed |
| **batch_size** | 16 | 4-32 | GPU utilization | Adjust for memory limits |
| **lr_g** | 0.002 | 0.0001-0.01 | Generator learning | Instability or slow training |
| **lr_d** | 0.002 | 0.0001-0.01 | Discriminator learning | Imbalanced G/D |
| **r1_gamma** | 10.0 | 1.0-50.0 | Gradient penalty | Mode collapse or artifacts |
| **latent_dim** | 512 | 128-1024 | Latent space size | More diversity vs stability |
| **num_epochs** | 100 | 50-500 | Training duration | Quality vs time |

---

## 🎯 Core Hyperparameters

### 1. Image Size (`image_size`)

**What it does**: Output resolution of generated images

**Default**: `128` (128×128 pixels)

**Options**:
```python
Config.image_size = 64    # Fast training, lower quality
Config.image_size = 128   # Balanced (recommended for T4)
Config.image_size = 256   # High quality, slower
Config.image_size = 512   # Very high quality, needs A100/V100
```

**Memory Requirements** (approximate):
- 64×64: ~8GB VRAM, batch_size=32
- 128×128: ~12GB VRAM, batch_size=16
- 256×256: ~14GB VRAM, batch_size=4
- 512×512: ~16GB+ VRAM, batch_size=1-2

**When to adjust**:
- **Use 64×64**: Quick prototyping, testing code
- **Use 128×128**: Production quality on T4, balanced speed/quality
- **Use 256×256**: Portfolio-quality images (requires more time)
- **Use 512×512**: State-of-the-art results (needs powerful GPU)

**Training time impact** (100 epochs on T4):
- 64×64: ~1-2 hours
- 128×128: ~4-6 hours
- 256×256: ~12-20 hours

---

### 2. Batch Size (`batch_size`)

**What it does**: Number of images processed simultaneously

**Default**: `16`

**Options**:
```python
Config.batch_size = 4     # Maximum safety (low memory)
Config.batch_size = 8     # Conservative
Config.batch_size = 16    # Optimal for T4 @ 128×128
Config.batch_size = 32    # Only for 64×64 or powerful GPUs
```

**Effects of batch size**:
- **Larger (32+)**:
  - ✅ Faster training
  - ✅ More stable gradients
  - ❌ Requires more memory
  - ❌ May reduce final quality slightly
  
- **Smaller (4-8)**:
  - ✅ Fits in limited memory
  - ✅ Can improve final quality
  - ❌ Slower training
  - ❌ Noisier gradients

**Rule of thumb**:
```
Max batch size = GPU_MEMORY_GB / (IMAGE_SIZE / 16)

Examples:
- T4 (16GB), 128×128: ~16 batch size
- T4 (16GB), 256×256: ~4 batch size
- V100 (32GB), 256×256: ~12 batch size
```

**When to adjust**:
- **Reduce if**: Getting OOM (Out of Memory) errors
- **Increase if**: Training is slow and you have spare memory

---

### 3. Learning Rates (`lr_g`, `lr_d`)

**What they do**: Step size for gradient descent

**Defaults**: 
- `lr_g = 0.002` (Generator)
- `lr_d = 0.002` (Discriminator)

**Typical ranges**:
```python
# Conservative (slow but stable)
Config.lr_g = 0.0001
Config.lr_d = 0.0001

# Standard (balanced)
Config.lr_g = 0.002
Config.lr_d = 0.002

# Aggressive (faster but risky)
Config.lr_g = 0.005
Config.lr_d = 0.005
```

**Signs you need to adjust**:

| Symptom | Solution |
|---------|----------|
| Loss explodes to NaN | Reduce both LRs by 10x |
| D loss → 0 quickly | Reduce `lr_d` or increase `lr_g` |
| G loss stuck high | Increase `lr_g` or reduce `lr_d` |
| Very slow improvement | Increase both LRs |
| Oscillating losses | Reduce both LRs |

**Advanced: Asymmetric LRs**:
```python
# If discriminator is too strong
Config.lr_g = 0.002
Config.lr_d = 0.001  # Slow down D

# If generator is too strong (rare)
Config.lr_g = 0.001
Config.lr_d = 0.002  # Speed up D
```

**Learning rate scheduling** (optional):
```python
# Add to training loop (train_stylegan2.py)
from torch.optim.lr_scheduler import ExponentialLR

g_scheduler = ExponentialLR(g_optimizer, gamma=0.99)
d_scheduler = ExponentialLR(d_optimizer, gamma=0.99)

# After each epoch:
g_scheduler.step()
d_scheduler.step()
```

---

### 4. R1 Regularization (`r1_gamma`)

**What it does**: Penalizes discriminator gradients (prevents overfitting)

**Default**: `10.0`

**Options**:
```python
Config.r1_gamma = 1.0    # Light regularization
Config.r1_gamma = 10.0   # Standard (recommended)
Config.r1_gamma = 20.0   # Strong regularization
Config.r1_gamma = 50.0   # Very strong (for mode collapse)
```

**When to adjust**:

| Issue | Adjustment |
|-------|------------|
| Mode collapse (same images) | **Increase** to 20-50 |
| Discriminator too weak | **Decrease** to 5.0 |
| Training unstable | **Increase** to 15-20 |
| Images too blurry | **Decrease** to 5.0 |

**How it works**:
```
Total D Loss = BCE Loss + (r1_gamma / 2) * ||∇D(real)||²
```

Higher `r1_gamma` = smoother discriminator gradients = more stable training

**Relationship with batch size**:
- Larger batch → can use lower r1_gamma
- Smaller batch → may need higher r1_gamma

---

### 5. Latent Dimension (`latent_dim`)

**What it does**: Size of random noise vector (controls diversity)

**Default**: `512`

**Options**:
```python
Config.latent_dim = 128   # Smaller, less diverse
Config.latent_dim = 256   # Medium
Config.latent_dim = 512   # Standard (recommended)
Config.latent_dim = 1024  # More expressive (slower)
```

**Effects**:
- **Larger (1024)**:
  - ✅ More diverse outputs
  - ✅ Richer latent space
  - ❌ Slower training
  - ❌ More parameters
  
- **Smaller (256)**:
  - ✅ Faster training
  - ✅ Fewer parameters
  - ❌ Less diversity
  - ❌ Simpler generations

**When to change**:
- **Increase to 1024**: If outputs are too similar or you have a very diverse dataset
- **Decrease to 256**: If training is too slow or you have limited data

---

### 6. Number of Epochs (`num_epochs`)

**What it does**: How long to train

**Default**: `100`

**Quality progression**:
```
Epoch   | Quality
--------|--------------------------------------------------
10-20   | Blobs of color, no structure
30-50   | Basic shapes, recognizable elements
50-100  | Clear images, some artifacts
100-200 | High quality, minimal artifacts
200-500 | Production quality, extremely sharp
```

**Recommended epochs by goal**:
```python
# Quick test
Config.num_epochs = 20

# Proof of concept
Config.num_epochs = 50

# Resume-worthy
Config.num_epochs = 100

# Portfolio showcase
Config.num_epochs = 200

# Publication quality
Config.num_epochs = 500
```

**How to know when to stop**:
1. Monitor generated samples visually
2. Track FID score (lower is better)
3. If quality plateaus for 50+ epochs, training is done

---

## 🔧 Advanced Hyperparameters

### 7. EMA Beta (`ema_beta`)

**What it does**: Smoothing factor for Exponential Moving Average

**Default**: `0.999`

```python
Config.ema_beta = 0.99    # Less smoothing, faster updates
Config.ema_beta = 0.999   # Standard
Config.ema_beta = 0.9999  # More smoothing, slower updates
```

**Effect**: Higher = smoother, more stable outputs (but slower to improve)

---

### 8. Lazy Regularization Interval (`lazy_reg_interval`)

**What it does**: How often to apply R1 penalty

**Default**: `16` (every 16 discriminator steps)

```python
Config.lazy_reg_interval = 4    # More frequent (slower, more stable)
Config.lazy_reg_interval = 16   # Standard
Config.lazy_reg_interval = 32   # Less frequent (faster, less stable)
```

**Trade-off**: Lower = more stable but slower training

---

### 9. Save Intervals

**What they do**: How often to save samples and checkpoints

```python
Config.save_interval = 5         # Save samples every 5 epochs
Config.checkpoint_interval = 10  # Save checkpoint every 10 epochs
```

**Recommendations**:
- **Short training (<50 epochs)**: `save_interval = 2`, `checkpoint_interval = 5`
- **Medium training (100 epochs)**: `save_interval = 5`, `checkpoint_interval = 10`
- **Long training (500+ epochs)**: `save_interval = 10`, `checkpoint_interval = 25`

---

## 🎨 Scenario-Based Configurations

### Scenario 1: Quick Prototype (1 hour)

**Goal**: Test if everything works

```python
Config.image_size = 64
Config.batch_size = 32
Config.num_epochs = 20
Config.lr_g = 0.002
Config.lr_d = 0.002
Config.r1_gamma = 10.0
```

**Expected**: Blurry images, basic shapes

---

### Scenario 2: Resume Demo (4 hours)

**Goal**: Decent quality for portfolio

```python
Config.image_size = 128
Config.batch_size = 16
Config.num_epochs = 100
Config.lr_g = 0.002
Config.lr_d = 0.002
Config.r1_gamma = 10.0
```

**Expected**: Sharp, diverse images

---

### Scenario 3: Production Quality (16+ hours)

**Goal**: State-of-the-art results

```python
Config.image_size = 256
Config.batch_size = 4
Config.num_epochs = 300
Config.lr_g = 0.0015
Config.lr_d = 0.0015
Config.r1_gamma = 15.0
Config.latent_dim = 512
Config.ema_beta = 0.9999
```

**Expected**: Publication-quality images

---

### Scenario 4: Limited Memory (Small GPU)

**Goal**: Train on <8GB GPU

```python
Config.image_size = 64
Config.batch_size = 8
Config.num_epochs = 150
Config.lr_g = 0.002
Config.lr_d = 0.002
Config.r1_gamma = 10.0
Config.use_amp = True  # Enable mixed precision
```

---

### Scenario 5: Fighting Mode Collapse

**Goal**: Images all look the same

```python
Config.r1_gamma = 30.0          # Increase from 10
Config.lr_d = 0.001             # Slow down discriminator
Config.lr_g = 0.002             # Keep generator faster
Config.lazy_reg_interval = 8    # More frequent regularization
```

---

## 📊 Hyperparameter Tuning Process

### Step-by-Step Optimization

1. **Start with defaults**
   ```python
   # Use recommended baseline
   Config.image_size = 128
   Config.batch_size = 16
   Config.num_epochs = 100
   # ... (all other defaults)
   ```

2. **Train for 20-30 epochs**
   - Evaluate sample quality
   - Check loss curves
   - Monitor training speed

3. **Identify issues**
   - Mode collapse → increase `r1_gamma`
   - Instability → reduce learning rates
   - Slow training → increase batch size or LR
   - OOM errors → reduce batch size or image size

4. **Adjust ONE parameter at a time**
   - Change `r1_gamma` from 10 → 20
   - Train another 20 epochs
   - Compare results

5. **Iterate**
   - Keep changes that improve quality
   - Revert changes that hurt quality

6. **Final long training**
   - Once hyperparameters are tuned
   - Train for 200-500 epochs
   - Compute FID score

---

## 🔍 Monitoring & Debugging

### What to Watch During Training

**Loss Curves**:
```
Good training:
D_loss: 0.3-0.7, slowly decreasing
G_loss: 0.5-1.5, slowly decreasing

Warning signs:
D_loss → 0 very fast: D too strong, reduce lr_d
G_loss → 10+: G struggling, increase lr_g or reduce r1_gamma
Both oscillating wildly: Reduce both LRs
```

**Generated Samples**:
```
Epoch 20:  Color blobs, no detail
Epoch 50:  Basic shapes forming
Epoch 100: Clear images, some artifacts
Epoch 200: Sharp, diverse, minimal artifacts
```

**FID Score** (lower is better):
```
FID 100+: Very early training
FID 50-100: Making progress
FID 20-50: Good quality
FID < 20: Excellent quality
```

---

## 💡 Expert Tips

1. **Start conservative, then experiment**
   - Use defaults first
   - Only change if you see specific issues

2. **Batch size × LR relationship**
   - If you double batch size, multiply LR by 1.4× (√2)
   - Example: batch=8, lr=0.002 → batch=16, lr=0.0028

3. **Dataset size matters**
   - Small dataset (<5k): Use stronger regularization (r1_gamma=20)
   - Large dataset (>50k): Can reduce regularization (r1_gamma=5)

4. **Resolution scaling**
   - To go from 128 → 256, train at 128 first
   - Then fine-tune at 256 starting from 128 checkpoint
   - Saves ~50% training time

5. **Save compute with mixed precision**
   - Always use `Config.use_amp = True` on modern GPUs
   - ~2x speedup with negligible quality loss

---

## 📝 Your Hyperparameter Log

**Track your experiments**:

```
Experiment 1:
- image_size: 128
- batch_size: 16
- epochs: 100
- lr_g: 0.002, lr_d: 0.002
- r1_gamma: 10.0
- Result: FID 35, good quality but some mode collapse

Experiment 2:
- Same as above but r1_gamma: 20.0
- Result: FID 28, more diverse, less collapse ✓

Experiment 3:
- Same as #2 but epochs: 200
- Result: FID 22, excellent quality ✓✓
```

---

## 🎯 Final Recommendations

**For Resume/Portfolio**:
```python
# Best balance of quality, time, and compute
Config.image_size = 128
Config.batch_size = 16
Config.num_epochs = 150
Config.lr_g = 0.002
Config.lr_d = 0.002
Config.r1_gamma = 10.0
Config.latent_dim = 512
Config.save_interval = 5
Config.checkpoint_interval = 10
```

**Training time**: ~6 hours on T4
**Expected FID**: <30
**Quality**: Portfolio-ready

Good luck! 🚀
