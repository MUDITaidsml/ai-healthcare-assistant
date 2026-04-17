$source = "c:\Users\Mudit\Desktop\RAG_Health_Projecttttttttttttt"
$destination = "C:\Users\Mudit\Desktop\RAG_Health_Project_Compressed.zip"

# Remove existing zip if it exists
if (Test-Path $destination) { 
    Write-Host "Removing existing zip file..."
    Remove-Item $destination 
}

Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$compressionLevel = [System.IO.Compression.CompressionLevel]::Optimal

Write-Host "Scanning files in $source..."

function Get-Files($path, $exclude) {
    $items = Get-ChildItem -Path $path
    foreach ($item in $items) {
        if ($exclude -contains $item.Name) {
            continue
        }
        if ($item.PSIsContainer) {
            Get-Files $item.FullName $exclude
        } else {
            $item
        }
    }
}

$excludeList = @("node_modules", "venv", ".git", "__pycache__", ".idea", ".vscode", "dist", "build", "coverage", ".DS_Store", "site-packages")
$files = Get-Files $source $excludeList
$totalCount = $files.Count
$totalSize = ($files | Measure-Object -Property Length -Sum).Sum
Write-Host "Found $totalCount files. Total Size: $([math]::round($totalSize/1MB, 2)) MB"

Write-Host "Starting compression..."
try {
    $zip = [System.IO.Compression.ZipFile]::Open($destination, [System.IO.Compression.ZipArchiveMode]::Create)
} catch {
    Write-Error "Failed to create zip file: $_"
    exit 1
}

if ($null -eq $zip) {
    Write-Error "Zip object is null after Open()"
    exit 1
}

$startTime = Get-Date
$processedCount = 0
$processedSize = 0
$lastUpdate = $startTime

foreach ($file in $files) {
    try {
        $relativePath = $file.FullName.Substring($source.Length + 1)
        # Ensure relative path doesn't start with slash
        if ($relativePath.StartsWith("\")) { $relativePath = $relativePath.Substring(1) }
        
        [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $file.FullName, $relativePath, $compressionLevel) | Out-Null
        
        $processedCount++
        $processedSize += $file.Length
        
        # Update progress every 1 second
        $currentTime = Get-Date
        if (($currentTime - $lastUpdate).TotalSeconds -gt 1) {
            $elapsed = ($currentTime - $startTime).TotalSeconds
            if ($elapsed -gt 0) {
                $speed = $processedSize / $elapsed # bytes per second
                $remainingSize = $totalSize - $processedSize
                $eta = if ($speed -gt 0) { $remainingSize / $speed } else { 0 }
                
                $percent = [math]::round(($processedSize / $totalSize) * 100, 1)
                Write-Host "Progress: $percent% - ETA: $([math]::round($eta, 0)) sec - Processed: $processedCount/$totalCount files"
            }
            $lastUpdate = $currentTime
        }
    } catch {
        Write-Warning "Could not compress file: $($file.FullName). Error: $_"
    }
}

$zip.Dispose()
$endTime = Get-Date
$duration = ($endTime - $startTime).TotalSeconds
Write-Host "Compression Complete!"
Write-Host "Saved to: $destination"
Write-Host "Total Time: $([math]::round($duration, 2)) seconds"
