# Manual Dataset Download Instructions

## Direct Download Link

**Kaggle Dataset:** Chest X-Ray Images (Pneumonia)

**Direct Download URL:**
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia/download

## Step-by-Step Instructions

### 1. Download the Dataset

1. **Click this link:** https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia/download
2. You'll be redirected to Kaggle (log in if needed)
3. The download will start automatically
4. File name: `chest-xray-pneumonia.zip` (~1.2 GB)
5. Save to your Downloads folder

### 2. Extract the Dataset

Once downloaded, extract the zip file:

**Option A: Using PowerShell**
```powershell
# Navigate to backend directory
cd c:\Users\Mudit\Desktop\RAG_Health_Projecttttttttttttt\backend

# Create raw directory
New-Item -ItemType Directory -Path "data\xray_dataset\raw" -Force

# Extract the zip file (adjust path if needed)
Expand-Archive -Path "$env:USERPROFILE\Downloads\chest-xray-pneumonia.zip" -DestinationPath "data\xray_dataset\raw" -Force
```

**Option B: Manual Extraction**
1. Right-click on `chest-xray-pneumonia.zip`
2. Select "Extract All..."
3. Extract to: `c:\Users\Mudit\Desktop\RAG_Health_Projecttttttttttttt\backend\data\xray_dataset\raw`

### 3. Organize the Dataset

Run this script to organize the data:

```powershell
cd backend
python scripts/organize_dataset.py
```

### 4. Train the Model

```powershell
python scripts/train_xray_model.py
```

---

## Alternative: Smaller Sample Dataset

If the full dataset is too large, you can use a smaller sample:

**COVID-19 Radiography Database (smaller, ~500 MB):**
https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database/download

---

## What's in the Dataset

After extraction, you'll have:

```
backend/data/xray_dataset/raw/chest_xray/
├── train/
│   ├── NORMAL/      (~1,341 images)
│   └── PNEUMONIA/   (~3,875 images)
├── val/
│   ├── NORMAL/      (~8 images)
│   └── PNEUMONIA/   (~8 images)
└── test/
    ├── NORMAL/      (~234 images)
    └── PNEUMONIA/   (~390 images)
```

**Total:** ~5,856 chest X-ray images

---

## Quick Commands Summary

```powershell
# After downloading chest-xray-pneumonia.zip to Downloads:

cd c:\Users\Mudit\Desktop\RAG_Health_Projecttttttttttttt\backend

# Extract
Expand-Archive -Path "$env:USERPROFILE\Downloads\chest-xray-pneumonia.zip" -DestinationPath "data\xray_dataset\raw" -Force

# Organize
python scripts/organize_dataset.py

# Train
python scripts/train_xray_model.py
```

---

## Need Help?

If you have any issues:
1. Make sure the zip file is fully downloaded
2. Check that you have enough disk space (~3 GB needed)
3. Verify the extraction path is correct

The training will take ~5-10 minutes with GPU once the data is ready!
