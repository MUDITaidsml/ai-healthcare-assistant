"""
Organize manually downloaded dataset
Run this after extracting chest-xray-pneumonia.zip
"""
import shutil
from pathlib import Path
from tqdm import tqdm
import json


def organize_dataset():
    """Organize dataset into processed directory"""
    print("=" * 70)
    print("Organizing Chest X-Ray Dataset")
    print("=" * 70)
    
    backend_dir = Path(__file__).parent.parent
    raw_dir = backend_dir / "data" / "xray_dataset" / "raw"
    processed_dir = backend_dir / "data" / "xray_dataset" / "processed"
    
    chest_xray_dir = raw_dir / "chest_xray"
    
    # Check if dataset exists
    if not chest_xray_dir.exists():
        print(f"\n❌ Dataset not found at: {chest_xray_dir}")
        print("\nPlease:")
        print("1. Download from: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia/download")
        print(f"2. Extract to: {raw_dir}")
        print("3. Run this script again")
        return False
    
    print(f"\n✓ Found dataset at: {chest_xray_dir}")
    
    # Create processed directory structure
    print("\nCreating directory structure...")
    for split in ['train', 'val', 'test']:
        for category in ['NORMAL', 'PNEUMONIA']:
            target_dir = processed_dir / split / category
            target_dir.mkdir(parents=True, exist_ok=True)
    
    print("✓ Directory structure created")
    
    # Copy files with progress
    print("\nOrganizing images...")
    stats = {'train': {}, 'val': {}, 'test': {}}
    
    for split in ['train', 'val', 'test']:
        source_split = chest_xray_dir / split
        
        if not source_split.exists():
            print(f"⚠ Warning: {split} directory not found")
            continue
        
        for category in ['NORMAL', 'PNEUMONIA']:
            source_category = source_split / category
            target_category = processed_dir / split / category
            
            if not source_category.exists():
                print(f"⚠ Warning: {split}/{category} not found")
                continue
            
            # Get all image files
            image_files = list(source_category.glob("*.jpeg")) + list(source_category.glob("*.jpg"))
            
            # Copy with progress bar
            copied = 0
            for img_file in tqdm(image_files, desc=f"{split}/{category}", leave=False):
                target_file = target_category / img_file.name
                if not target_file.exists():
                    shutil.copy2(img_file, target_file)
                    copied += 1
            
            stats[split][category] = len(image_files)
            print(f"  ✓ {split}/{category}: {len(image_files)} images")
    
    # Save metadata
    metadata = {
        "dataset_name": "chest-xray-pneumonia",
        "source": "Kaggle - paultimothymooney/chest-xray-pneumonia",
        "classes": ["NORMAL", "PNEUMONIA"],
        "splits": stats
    }
    
    metadata_file = backend_dir / "data" / "xray_dataset" / "dataset_metadata.json"
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n✓ Metadata saved to: {metadata_file}")
    
    # Print summary
    total = sum(sum(split.values()) for split in stats.values())
    print("\n" + "=" * 70)
    print("✓ DATASET ORGANIZED!")
    print("=" * 70)
    print(f"\nTotal images: {total}")
    print(f"Location: {processed_dir}")
    
    print("\nDataset Statistics:")
    for split, counts in stats.items():
        split_total = sum(counts.values())
        print(f"\n  {split.upper()}: {split_total} images")
        for category, count in counts.items():
            print(f"    - {category}: {count}")
    
    print("\n" + "=" * 70)
    print("Next step: Train the model")
    print("  python scripts/train_xray_model.py")
    print("=" * 70)
    
    return True


if __name__ == "__main__":
    import sys
    success = organize_dataset()
    sys.exit(0 if success else 1)
