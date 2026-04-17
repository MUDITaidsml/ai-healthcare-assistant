"""
One-Click Kaggle Setup Helper
Run this after downloading kaggle.json from Kaggle
"""
import os
from pathlib import Path
import shutil

def setup_kaggle_credentials():
    """Automatically find and install kaggle.json"""
    print("=" * 70)
    print("Kaggle Credentials Setup Helper")
    print("=" * 70)
    
    # Target location
    kaggle_dir = Path.home() / ".kaggle"
    target_path = kaggle_dir / "kaggle.json"
    
    # Check if already exists
    if target_path.exists():
        print("\n✓ Kaggle credentials already installed!")
        print(f"✓ Location: {target_path}")
        print("\nYou're ready to train! Run:")
        print("  python scripts/run_training.py")
        return True
    
    # Common download locations
    possible_locations = [
        Path.home() / "Downloads" / "kaggle.json",
        Path.home() / "Desktop" / "kaggle.json",
        Path("kaggle.json"),  # Current directory
    ]
    
    print("\nSearching for kaggle.json...")
    
    found_path = None
    for path in possible_locations:
        if path.exists():
            found_path = path
            print(f"✓ Found: {path}")
            break
    
    if found_path:
        # Create .kaggle directory
        kaggle_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy file
        shutil.copy2(found_path, target_path)
        
        # Set permissions (important for Linux/Mac)
        try:
            os.chmod(target_path, 0o600)
        except:
            pass
        
        print(f"\n✓ Kaggle credentials installed successfully!")
        print(f"✓ Location: {target_path}")
        print("\n" + "=" * 70)
        print("✓ SETUP COMPLETE!")
        print("=" * 70)
        print("\nNext step: Run training")
        print("  python scripts/run_training.py")
        
        return True
    
    else:
        print("\n❌ kaggle.json not found in common locations")
        print("\nPlease:")
        print("1. Download kaggle.json from: https://www.kaggle.com/account")
        print("   (Click 'Create New API Token' in the API section)")
        print("\n2. Save it to your Downloads folder")
        print("\n3. Run this script again:")
        print("   python scripts/setup_kaggle_helper.py")
        
        print("\nOr manually copy it:")
        print(f"   Copy kaggle.json to: {target_path}")
        
        return False


if __name__ == "__main__":
    import sys
    success = setup_kaggle_credentials()
    sys.exit(0 if success else 1)
