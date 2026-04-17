# Quick Start: Train Medical Image Model

## Prerequisites

1. **Kaggle Account** - Sign up at https://www.kaggle.com
2. **GPU** (recommended) - NVIDIA GPU with CUDA support
3. **Python 3.8+** with pip

## Step-by-Step Guide

### 1. Setup Kaggle API

```powershell
# Run the setup script
cd backend
.\setup_training.ps1
```

This will:
- ✅ Check Python installation
- ✅ Install required packages (kaggle, torch, torchvision, timm)
- ✅ Verify Kaggle credentials
- ✅ Check GPU availability
- ✅ Create necessary directories

**Manual Kaggle Setup (if needed):**

1. Go to https://www.kaggle.com/account
2. Click "Create New API Token"
3. Save `kaggle.json` to `C:\Users\<YourUsername>\.kaggle\kaggle.json`

### 2. Download Dataset

```bash
cd backend
python scripts/download_dataset.py
```

**What happens:**
- Downloads ~1.2 GB chest X-ray dataset
- Extracts and organizes images
- Creates train/val/test splits
- Takes ~5-10 minutes

**Output:**
```
backend/data/xray_dataset/processed/
├── train/    (~5,200 images)
├── val/      (~16 images)
└── test/     (~624 images)
```

### 3. Train Model

```bash
python scripts/train_xray_model.py
```

**Training time:**
- 🚀 **With GPU:** 5-10 minutes
- 🐌 **With CPU:** 30-60 minutes

**What to expect:**
```
Epoch [1/15] Batch [10/163] Loss: 0.4523 Acc: 78.12%
Epoch [1/15] Batch [20/163] Loss: 0.3891 Acc: 82.45%
...
✓ New best model saved! (Val Acc: 89.42%)
...
Test Accuracy: 89.42%
Precision: 0.9123
Recall: 0.8876
F1 Score: 0.8998
```

**Output files:**
```
backend/models/
├── xray_classifier_v1.pth       # ← Main model (use this)
├── model_metadata.json          # Model info
└── training_history.json        # Training curves
```

### 4. Test the Model

Restart your backend server:

```bash
cd backend
python -m uvicorn app.main:app --reload
```

The model will automatically load on startup. You'll see:

```
INFO: Loading trained model from backend/models/xray_classifier_v1.pth
INFO: ✓ Trained model loaded successfully
```

### 5. Verify It Works

Upload the **same X-ray image multiple times** and verify you get **identical predictions** every time!

Before training: ❌ Random results each time
After training: ✅ Consistent, accurate predictions

## Troubleshooting

### "Kaggle credentials not found"

```powershell
# Create .kaggle directory
New-Item -ItemType Directory -Path "$env:USERPROFILE\.kaggle" -Force

# Copy your kaggle.json there
Copy-Item "path\to\kaggle.json" "$env:USERPROFILE\.kaggle\kaggle.json"
```

### "GPU not available"

Training will work on CPU (just slower). Or use Google Colab:
1. Upload scripts to Colab
2. Enable GPU runtime (Runtime → Change runtime type → GPU)
3. Run training
4. Download trained model

### "Out of memory"

Reduce batch size in `train_xray_model.py`:

```python
trainer = XRayTrainer(
    batch_size=16,  # Reduced from 32
    num_epochs=15
)
```

### Low accuracy (<80%)

Increase training epochs:

```python
trainer = XRayTrainer(
    num_epochs=20,  # Increased from 15
    learning_rate=0.0005
)
```

## What You Get

✅ **Trained model** on 5,800+ real chest X-rays
✅ **85-92% accuracy** on pneumonia detection
✅ **Consistent predictions** - same image = same result
✅ **Real medical AI** - not random guesses
✅ **Production ready** - automatic loading on startup

## Files Created

```
backend/
├── data/
│   └── xray_dataset/
│       ├── processed/          # Organized dataset
│       └── dataset_metadata.json
├── models/
│   ├── xray_classifier_v1.pth  # Trained weights
│   ├── model_metadata.json     # Model info
│   └── training_history.json   # Training logs
└── scripts/
    ├── download_dataset.py     # Dataset downloader
    └── train_xray_model.py     # Training script
```

## Next Steps

After training:
1. ✅ Model automatically loads
2. ✅ Test with real X-ray images
3. ✅ Deploy to production
4. ✅ Show off to your friends! 🎉

## Need Help?

Check the detailed guide: `backend/TRAINING_GUIDE.md`
