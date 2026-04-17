# Quick Setup Script for Medical Image Training
# Run this before training the model

Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host "Medical Image Model Training Setup" -ForegroundColor Cyan
Write-Host "=" * 60 -ForegroundColor Cyan

# Check Python
Write-Host "`nChecking Python installation..." -ForegroundColor Yellow
python --version
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Python not found!" -ForegroundColor Red
    exit 1
}

# Install required packages
Write-Host "`nInstalling required packages..." -ForegroundColor Yellow
pip install kaggle torch torchvision timm pillow

if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Package installation failed!" -ForegroundColor Red
    exit 1
}

# Check for Kaggle credentials
Write-Host "`nChecking Kaggle credentials..." -ForegroundColor Yellow
$kaggleJson = "$env:USERPROFILE\.kaggle\kaggle.json"

if (Test-Path $kaggleJson) {
    Write-Host "✓ Kaggle credentials found" -ForegroundColor Green
}
else {
    Write-Host "⚠ Kaggle credentials NOT found!" -ForegroundColor Red
    Write-Host "`nPlease follow these steps:" -ForegroundColor Yellow
    Write-Host "1. Go to https://www.kaggle.com/account"
    Write-Host "2. Click 'Create New API Token'"
    Write-Host "3. Save kaggle.json to: $env:USERPROFILE\.kaggle\kaggle.json"
    Write-Host ""
    
    $response = Read-Host "Do you want to set up Kaggle credentials now? (y/n)"
    if ($response -eq 'y') {
        # Create .kaggle directory
        New-Item -ItemType Directory -Path "$env:USERPROFILE\.kaggle" -Force | Out-Null
        
        Write-Host "`nPlease paste the path to your downloaded kaggle.json file:"
        $kagglePath = Read-Host
        
        if (Test-Path $kagglePath) {
            Copy-Item $kagglePath "$env:USERPROFILE\.kaggle\kaggle.json"
            Write-Host "✓ Kaggle credentials installed" -ForegroundColor Green
        }
        else {
            Write-Host "ERROR: File not found at $kagglePath" -ForegroundColor Red
            exit 1
        }
    }
    else {
        Write-Host "Please set up Kaggle credentials manually before training" -ForegroundColor Yellow
        exit 1
    }
}

# Check GPU
Write-Host "`nChecking GPU availability..." -ForegroundColor Yellow
python -c "import torch; print('✓ GPU Available:', torch.cuda.is_available()); print('GPU Name:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"

# Create directories
Write-Host "`nCreating directories..." -ForegroundColor Yellow
New-Item -ItemType Directory -Path ".\data\xray_dataset" -Force | Out-Null
New-Item -ItemType Directory -Path ".\models" -Force | Out-Null
Write-Host "✓ Directories created" -ForegroundColor Green

Write-Host "`n" + "=" * 60 -ForegroundColor Cyan
Write-Host "✓ Setup Complete!" -ForegroundColor Green
Write-Host "=" * 60 -ForegroundColor Cyan

Write-Host "`nNext steps:" -ForegroundColor Yellow
Write-Host "1. Run: python scripts/download_dataset.py"
Write-Host "2. Run: python scripts/train_xray_model.py"
Write-Host "3. Wait for training to complete (~5-10 minutes with GPU)"
Write-Host ""
