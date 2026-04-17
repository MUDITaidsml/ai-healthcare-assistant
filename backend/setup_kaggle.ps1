# Automated Kaggle Setup for Windows
# This script helps you set up Kaggle API credentials

Write-Host "=" * 70 -ForegroundColor Cyan
Write-Host "Kaggle API Setup for Medical Image Training" -ForegroundColor Cyan
Write-Host "=" * 70 -ForegroundColor Cyan

$kaggleDir = "$env:USERPROFILE\.kaggle"
$kaggleJson = "$kaggleDir\kaggle.json"

# Check if credentials already exist
if (Test-Path $kaggleJson) {
    Write-Host "`n✓ Kaggle credentials found at: $kaggleJson" -ForegroundColor Green
    Write-Host "`nYou're all set! Run the download script:" -ForegroundColor Yellow
    Write-Host "  python scripts/download_dataset.py" -ForegroundColor White
    exit 0
}

Write-Host "`n⚠ Kaggle credentials NOT found" -ForegroundColor Yellow
Write-Host "`nTo download the chest X-ray dataset, you need Kaggle API credentials." -ForegroundColor White

Write-Host "`n" + "=" * 70 -ForegroundColor Cyan
Write-Host "STEP 1: Get Your Kaggle API Token" -ForegroundColor Cyan
Write-Host "=" * 70 -ForegroundColor Cyan

Write-Host "`n1. Open your browser and go to:" -ForegroundColor Yellow
Write-Host "   https://www.kaggle.com/account" -ForegroundColor White

Write-Host "`n2. Scroll down to the 'API' section" -ForegroundColor Yellow

Write-Host "`n3. Click 'Create New API Token'" -ForegroundColor Yellow
Write-Host "   (This will download a file called 'kaggle.json')" -ForegroundColor White

Write-Host "`n4. Note where the file was downloaded (usually Downloads folder)" -ForegroundColor Yellow

Write-Host "`n" + "=" * 70 -ForegroundColor Cyan
Write-Host "STEP 2: Install the Credentials" -ForegroundColor Cyan
Write-Host "=" * 70 -ForegroundColor Cyan

$response = Read-Host "`nHave you downloaded kaggle.json? (y/n)"

if ($response -eq 'y' -or $response -eq 'Y') {
    # Create .kaggle directory
    Write-Host "`nCreating Kaggle directory..." -ForegroundColor Yellow
    New-Item -ItemType Directory -Path $kaggleDir -Force | Out-Null
    Write-Host "✓ Created: $kaggleDir" -ForegroundColor Green
    
    # Ask for file location
    Write-Host "`nWhere is your kaggle.json file?" -ForegroundColor Yellow
    Write-Host "Common locations:" -ForegroundColor Gray
    Write-Host "  - $env:USERPROFILE\Downloads\kaggle.json" -ForegroundColor Gray
    Write-Host "  - C:\Users\$env:USERNAME\Downloads\kaggle.json" -ForegroundColor Gray
    
    $defaultPath = "$env:USERPROFILE\Downloads\kaggle.json"
    Write-Host "`nEnter path (or press Enter for: $defaultPath):" -ForegroundColor Yellow
    $kagglePath = Read-Host
    
    if ([string]::IsNullOrWhiteSpace($kagglePath)) {
        $kagglePath = $defaultPath
    }
    
    # Check if file exists
    if (Test-Path $kagglePath) {
        # Copy file
        Copy-Item $kagglePath $kaggleJson -Force
        Write-Host "`n✓ Kaggle credentials installed successfully!" -ForegroundColor Green
        Write-Host "✓ Location: $kaggleJson" -ForegroundColor Green
        
        Write-Host "`n" + "=" * 70 -ForegroundColor Cyan
        Write-Host "✓ SETUP COMPLETE!" -ForegroundColor Green
        Write-Host "=" * 70 -ForegroundColor Cyan
        
        Write-Host "`nNext steps:" -ForegroundColor Yellow
        Write-Host "1. Run: python scripts/download_dataset.py" -ForegroundColor White
        Write-Host "2. Run: python scripts/train_xray_model.py" -ForegroundColor White
        Write-Host "3. Wait ~5-10 minutes for training to complete" -ForegroundColor White
        
    }
    else {
        Write-Host "`n❌ File not found at: $kagglePath" -ForegroundColor Red
        Write-Host "`nPlease check the path and try again." -ForegroundColor Yellow
        Write-Host "Run this script again: .\setup_kaggle.ps1" -ForegroundColor White
        exit 1
    }
    
}
else {
    Write-Host "`n" + "=" * 70 -ForegroundColor Cyan
    Write-Host "Manual Setup Instructions" -ForegroundColor Cyan
    Write-Host "=" * 70 -ForegroundColor Cyan
    
    Write-Host "`n1. Go to: https://www.kaggle.com/account" -ForegroundColor Yellow
    Write-Host "2. Click 'Create New API Token'" -ForegroundColor Yellow
    Write-Host "3. Download kaggle.json" -ForegroundColor Yellow
    Write-Host "4. Move it to: $kaggleJson" -ForegroundColor Yellow
    Write-Host "5. Run this script again: .\setup_kaggle.ps1" -ForegroundColor Yellow
    
    Write-Host "`nOr run this command manually:" -ForegroundColor Gray
    Write-Host "  Copy-Item 'path\to\kaggle.json' '$kaggleJson'" -ForegroundColor White
}

Write-Host ""
