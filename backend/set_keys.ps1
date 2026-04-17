$envFile = "$PSScriptRoot\.env"

Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "   Health App API Key Setup" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "To enable the powerful Medical AI (Mistral 7B), you need a HuggingFace API Token."
Write-Host "Get it for free at: https://huggingface.co/settings/tokens"
Write-Host ""

$token = Read-Host "Please paste your HuggingFace Token (hf_...)"

if ([string]::IsNullOrWhiteSpace($token)) {
    Write-Host "No token entered. Exiting." -ForegroundColor Red
    exit
}

# Read existing .env content
$content = Get-Content $envFile -Raw -ErrorAction SilentlyContinue
if ($null -eq $content) { $content = "" }

# Remove existing token line if present
$lines = $content -split "`r`n" | Where-Object { $_ -notmatch "^HUGGINGFACEHUB_API_TOKEN=" }
$newContent = $lines -join "`r`n"

# Append new token
$newContent += "`r`nHUGGINGFACEHUB_API_TOKEN=$token"

# Write back to .env
Set-Content -Path $envFile -Value $newContent
Write-Host "Success! Token saved to .env" -ForegroundColor Green
Write-Host "Please restart your backend server for changes to take effect." -ForegroundColor Yellow
