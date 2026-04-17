# Simple Kaggle Setup Check
Write-Host "Checking Kaggle API credentials..." -ForegroundColor Cyan

$kaggleJson = "$env:USERPROFILE\.kaggle\kaggle.json"

if (Test-Path $kaggleJson) {
    Write-Host "✓ Kaggle credentials found!" -ForegroundColor Green
    Write-Host "Ready to download dataset." -ForegroundColor Green
}
else {
    Write-Host "❌ Kaggle credentials NOT found" -ForegroundColor Red
    Write-Host ""
    Write-Host "Quick Setup:" -ForegroundColor Yellow
    Write-Host "1. Go to: https://www.kaggle.com/account"
    Write-Host "2. Click 'Create New API Token'"
    Write-Host "3. Download kaggle.json"
    Write-Host "4. Run these commands:" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "   New-Item -ItemType Directory -Path `"$env:USERPROFILE\.kaggle`" -Force" -ForegroundColor White
    Write-Host "   Copy-Item `"$env:USERPROFILE\Downloads\kaggle.json`" `"$kaggleJson`"" -ForegroundColor White
    Write-Host ""
}
