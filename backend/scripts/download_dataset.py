"""
Download Kaggle dataset with progress bar
"""
import os
import sys
from pathlib import Path
import subprocess
import time
import zipfile
from tqdm import tqdm


def download_with_progress():
    """Download dataset and show progress"""
    print("=" * 70)
    print("Downloading Chest X-Ray Dataset from Kaggle")
    print("=" * 70)
    
    # Setup paths
    backend_dir = Path(__file__).parent.parent
    raw_dir = backend_dir / "data" / "xray_dataset" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    zip_file = raw_dir / "chest-xray-pneumonia.zip"
    
    # Remove old zip if exists
    if zip_file.exists():
        print(f"\nRemoving old download: {zip_file}")
        zip_file.unlink()
    
    print(f"\nDownload location: {raw_dir}")
    print("Dataset size: ~1.2 GB")
    print("\nStarting download...\n")
    
    # Download using kaggle CLI
    cmd = [
        "kaggle", "datasets", "download",
        "-d", "paultimothymooney/chest-xray-pneumonia",
        "-p", str(raw_dir)
    ]
    
    # Start download process
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )
    
    # Monitor file size for progress
    print("Downloading... (monitoring file size)")
    expected_size_mb = 1200  # Approximate size in MB
    
    start_time = time.time()
    last_size = 0
    
    while process.poll() is None:
        time.sleep(2)
        
        if zip_file.exists():
            current_size = zip_file.stat().st_size / (1024 * 1024)  # MB
            
            if current_size > last_size:
                elapsed = time.time() - start_time
                speed = current_size / elapsed if elapsed > 0 else 0
                percent = min((current_size / expected_size_mb) * 100, 99)
                
                # Progress bar
                bar_length = 40
                filled = int(bar_length * percent / 100)
                bar = '█' * filled + '░' * (bar_length - filled)
                
                print(f"\r[{bar}] {percent:.1f}% | {current_size:.1f}/{expected_size_mb} MB | {speed:.1f} MB/s", end='', flush=True)
                
                last_size = current_size
    
    # Wait for process to complete
    process.wait()
    
    if process.returncode != 0:
        print("\n\n❌ Download failed!")
        return False
    
    print("\n\n✓ Download complete!")
    
    # Verify file exists
    if not zip_file.exists():
        print("❌ Zip file not found after download")
        return False
    
    final_size = zip_file.stat().st_size / (1024 * 1024)
    print(f"✓ Downloaded: {final_size:.1f} MB")
    
    # Extract with progress
    print("\nExtracting dataset...")
    print("This may take a few minutes...\n")
    
    try:
        with zipfile.ZipFile(zip_file, 'r') as zip_ref:
            members = zip_ref.namelist()
            
            with tqdm(total=len(members), desc="Extracting", unit="file") as pbar:
                for member in members:
                    zip_ref.extract(member, raw_dir)
                    pbar.update(1)
        
        print("\n✓ Extraction complete!")
        
        # Organize dataset
        print("\nOrganizing dataset structure...")
        organize_dataset(raw_dir)
        
        # Clean up zip file
        print(f"\nCleaning up: {zip_file}")
        zip_file.unlink()
        
        print("\n" + "=" * 70)
        print("✓ DATASET READY!")
        print("=" * 70)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error extracting: {e}")
        return False


def organize_dataset(raw_dir):
    """Organize dataset into train/val/test splits"""
    import shutil
    
    backend_dir = raw_dir.parent.parent
    processed_dir = backend_dir / "data" / "xray_dataset" / "processed"
    
    chest_xray_dir = raw_dir / "chest_xray"
    
    if not chest_xray_dir.exists():
        print(f"⚠ Warning: chest_xray directory not found in {raw_dir}")
        return
    
    # Create processed directory structure
    for split in ['train', 'val', 'test']:
        for category in ['NORMAL', 'PNEUMONIA']:
            target_dir = processed_dir / split / category
            target_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy files
    total_copied = 0
    for split in ['train', 'val', 'test']:
        source_split = chest_xray_dir / split
        
        if not source_split.exists():
            continue
        
        for category in ['NORMAL', 'PNEUMONIA']:
            source_category = source_split / category
            target_category = processed_dir / split / category
            
            if not source_category.exists():
                continue
            
            image_files = list(source_category.glob("*.jpeg")) + list(source_category.glob("*.jpg"))
            
            for img_file in tqdm(image_files, desc=f"{split}/{category}", leave=False):
                target_file = target_category / img_file.name
                if not target_file.exists():
                    shutil.copy2(img_file, target_file)
                    total_copied += 1
    
    print(f"✓ Organized {total_copied} images into processed directory")


if __name__ == "__main__":
    success = download_with_progress()
    
    if success:
        print("\nNext step: Run training")
        print("  python scripts/train_xray_model.py")
    else:
        print("\n❌ Download failed. Please check your internet connection and try again.")
    
    sys.exit(0 if success else 1)
