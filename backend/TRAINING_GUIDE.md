# Medical Image Model Training Guide

## Overview

This guide explains how to train the chest X-ray classification model on real medical imaging data from Kaggle.

## Prerequisites

### 1. Kaggle Account Setup

1. Create a Kaggle account at https://www.kaggle.com
2. Go to your account settings: https://www.kaggle.com/account
3. Scroll to "API" section
4. Click "Create New API Token"
5. This downloads `kaggle.json` to your computer

### 2. Install Kaggle Credentials

**Windows:**
```powershell
# Create .kaggle directory
New-Item -ItemType Directory -Path "$env:USERPROFILE\.kaggle" -Force

# Copy kaggle.json to the directory
Copy-Item "path\to\downloaded\kaggle.json" "$env:USERPROFILE\.kaggle\kaggle.json"
```

**Linux/Mac:**
```bash
mkdir -p ~/.kaggle
cp ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

### 3. Install Required Packages

```bash
pip install kaggle torch torchvision timm
```

## Training Steps

### Step 1: Download Dataset

```bash
cd backend
python scripts/download_dataset.py
```

This will:
- Download ~1.2 GB of chest X-ray images
- Extract and organize into train/val/test splits
- Create dataset metadata
- Takes ~5-10 minutes depending on internet speed

**Dataset Structure:**
```
backend/data/xray_dataset/
├── processed/
│   ├── train/
│   │   ├── NORMAL/
│   │   └── PNEUMONIA/
│   ├── val/
│   │   ├── NORMAL/
│   │   └── PNEUMONIA/
│   └── test/
│       ├── NORMAL/
│       └── PNEUMONIA/
└── dataset_metadata.json
```

### Step 2: Train Model

```bash
python scripts/train_xray_model.py
```

**Training Configuration:**
- **Epochs:** 15
- **Batch Size:** 32
- **Learning Rate:** 0.001 (with decay)
- **Optimizer:** Adam
- **Architecture:** EfficientNet-B0

**Training Time:**
- **With GPU:** 5-10 minutes
- **With CPU:** 30-60 minutes

**What Happens:**
1. Loads and preprocesses dataset
2. Applies data augmentation (rotation, flip, brightness)
3. Trains model with validation monitoring
4. Saves best model checkpoint
5. Evaluates on test set
6. Saves model weights and metadata

**Output Files:**
```
backend/models/
├── xray_classifier_v1.pth          # Trained model weights
├── xray_classifier_best.pth        # Best checkpoint during training
├── model_metadata.json             # Model info and metrics
└── training_history.json           # Loss/accuracy curves
```

### Step 3: Verify Training

Check the training output for:
- **Test Accuracy:** Should be >85%
- **F1 Score:** Should be >0.85
- **Precision/Recall:** Balanced metrics

Example output:
```
Test Accuracy: 89.42%
Precision: 0.9123
Recall: 0.8876
F1 Score: 0.8998
```

### Step 4: Use Trained Model

The model is automatically loaded when you restart the backend:

```bash
# Restart backend server
python -m uvicorn app.main:app --reload
```

The `image_analyzer.py` will automatically detect and load the trained model.

## Model Performance

### Expected Metrics

- **Accuracy:** 85-92% on test set
- **Precision:** 0.88-0.93
- **Recall:** 0.85-0.91
- **F1 Score:** 0.87-0.92

### What the Model Can Detect

**Trained Classifications:**
- **Normal:** Healthy chest X-ray
- **Pneumonia:** Bacterial or viral pneumonia

**Note:** The current model is binary (Normal vs Pneumonia). To detect more conditions (COVID-19, TB, etc.), you would need:
1. A multi-class dataset with those conditions
2. Retrain with more classes
3. Update the model architecture

## Troubleshooting

### Issue: "Kaggle credentials not found"

**Solution:**
```bash
# Verify kaggle.json exists
ls ~/.kaggle/kaggle.json  # Linux/Mac
dir $env:USERPROFILE\.kaggle\kaggle.json  # Windows

# Check permissions
chmod 600 ~/.kaggle/kaggle.json  # Linux/Mac
```

### Issue: "GPU not available"

**Solution:**
- Training will work on CPU (just slower)
- Or use Google Colab for free GPU:
  1. Upload scripts to Colab
  2. Enable GPU runtime
  3. Run training there
  4. Download trained model

### Issue: "Out of memory"

**Solution:**
```python
# In train_xray_model.py, reduce batch size:
trainer = XRayTrainer(
    batch_size=16,  # Reduced from 32
    num_epochs=15
)
```

### Issue: "Low accuracy (<80%)"

**Possible causes:**
1. Training interrupted too early
2. Learning rate too high/low
3. Data imbalance

**Solution:**
```python
# Increase epochs
trainer = XRayTrainer(
    num_epochs=20,  # Increased from 15
    learning_rate=0.0005  # Reduced learning rate
)
```

## Retraining

To retrain the model:

1. Delete old model:
```bash
rm backend/models/xray_classifier_v1.pth
```

2. Run training again:
```bash
python scripts/train_xray_model.py
```

## Advanced: Custom Dataset

To train on your own dataset:

1. Organize images:
```
backend/data/custom_dataset/
├── train/
│   ├── class1/
│   └── class2/
├── val/
│   ├── class1/
│   └── class2/
└── test/
    ├── class1/
    └── class2/
```

2. Modify training script:
```python
trainer = XRayTrainer(
    data_dir="backend/data/custom_dataset",
    num_epochs=20
)
```

## Next Steps

After training:

1. ✅ Model automatically loads on backend restart
2. ✅ Test with real X-ray images via API
3. ✅ Verify consistent predictions
4. ✅ Deploy to production

## Support

For issues:
1. Check logs in training output
2. Verify dataset downloaded correctly
3. Ensure GPU drivers installed (if using GPU)
4. Check model file exists in `backend/models/`
