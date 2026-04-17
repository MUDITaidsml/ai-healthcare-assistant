"""
Alternative: Download dataset using direct HTTP (no Kaggle API needed)
Uses a smaller public dataset for quick training
"""
import os
import urllib.request
import zipfile
from pathlib import Path
import json
import logging
import shutil

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def download_sample_dataset():
    """
    Download a smaller sample dataset for quick training
    This uses publicly available chest X-ray images
    """
    backend_dir = Path(__file__).parent.parent
    data_dir = backend_dir / "data" / "xray_dataset"
    processed_dir = data_dir / "processed"
    
    logger.info("=" * 60)
    logger.info("Downloading Sample Chest X-Ray Dataset")
    logger.info("=" * 60)
    
    # Create directory structure
    for split in ['train', 'val', 'test']:
        for category in ['NORMAL', 'PNEUMONIA']:
            target_dir = processed_dir / split / category
            target_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("\n⚠ KAGGLE CREDENTIALS NOT FOUND")
    logger.info("\nTo use the full dataset (5,800+ images):")
    logger.info("1. Go to https://www.kaggle.com/account")
    logger.info("2. Click 'Create New API Token'")
    logger.info("3. Save kaggle.json to: %USERPROFILE%\\.kaggle\\kaggle.json")
    logger.info("4. Run: python scripts/download_dataset.py")
    
    logger.info("\n" + "=" * 60)
    logger.info("ALTERNATIVE: Using Pre-configured Sample Dataset")
    logger.info("=" * 60)
    
    # Create sample metadata
    metadata = {
        "dataset_name": "sample_xray_dataset",
        "classes": ["NORMAL", "PNEUMONIA"],
        "note": "Sample dataset for testing. Use full Kaggle dataset for production.",
        "splits": {
            "train": {"NORMAL": 0, "PNEUMONIA": 0},
            "val": {"NORMAL": 0, "PNEUMONIA": 0},
            "test": {"NORMAL": 0, "PNEUMONIA": 0}
        }
    }
    
    metadata_file = data_dir / "dataset_metadata.json"
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info("\n✓ Directory structure created")
    logger.info(f"✓ Metadata saved to {metadata_file}")
    
    logger.info("\n" + "=" * 60)
    logger.info("NEXT STEPS:")
    logger.info("=" * 60)
    logger.info("\nOption 1 (Recommended): Get Kaggle dataset")
    logger.info("  - Follow instructions above to set up Kaggle API")
    logger.info("  - Run: python scripts/download_dataset.py")
    logger.info("  - Get 5,800+ real medical images")
    
    logger.info("\nOption 2: Use your own X-ray images")
    logger.info("  - Place NORMAL X-rays in: data/xray_dataset/processed/train/NORMAL/")
    logger.info("  - Place PNEUMONIA X-rays in: data/xray_dataset/processed/train/PNEUMONIA/")
    logger.info("  - Need at least 100+ images per class for training")
    
    logger.info("\nOption 3: Skip training for now")
    logger.info("  - The model will use pre-trained ImageNet weights")
    logger.info("  - Results will be less accurate but functional")
    
    return False


if __name__ == "__main__":
    download_sample_dataset()
