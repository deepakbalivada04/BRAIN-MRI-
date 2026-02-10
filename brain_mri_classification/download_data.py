import os
import shutil
import warnings
from pathlib import Path
from config import RAW_DATA_DIR, KAGGLE_DATASET, SUPPRESS_WARNINGS, DATASET_NAME

if SUPPRESS_WARNINGS:
    warnings.filterwarnings("ignore")


def download_and_extract_dataset():
    dataset_dir = RAW_DATA_DIR / DATASET_NAME
    if dataset_dir.exists() and any(dataset_dir.iterdir()):
        print(f"✔ Local dataset found at {dataset_dir}")
        print("  Skipping Kaggle download.")
        return True

    print("❌ Local dataset not found. Attempting Kaggle download...")

    kaggle_config = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_config.exists():
        print(f"❌ kaggle.json not found at {kaggle_config}")
        print("   Please download it from https://www.kaggle.com/account")
        
        if dataset_dir.exists() and any(dataset_dir.iterdir()):
             print(f"✔ Found existing dataset at {dataset_dir} despite missing config.")
             return True
             
        print("❌ Cannot download dataset and no local data found.")
        return False

    print(f"⏳ Downloading dataset: {KAGGLE_DATASET}")
    
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        print("✓ Kaggle authentication successful")
        
        api.dataset_download_files(KAGGLE_DATASET, path=RAW_DATA_DIR, unzip=True)
        print(f"✓ Dataset downloaded and extracted to {RAW_DATA_DIR}")
        return True
    except Exception as e:
        print(f"\n⚠ KAGGLE ERROR: {e}")
        if dataset_dir.exists() and any(dataset_dir.iterdir()):
             print(f"✔ Found existing dataset at {dataset_dir}. Ignoring download error.")
             return True
             
        print("❌ Failed to download dataset and no local copy found.")
        return False


def verify_dataset_structure():
    expected_classes = ["glioma", "meningioma", "pituitary", "notumor"]
    
    dataset_dir = RAW_DATA_DIR / DATASET_NAME
    training_dir = dataset_dir / "Training"
    
    print(f"🔍 Verifying dataset structure at: {dataset_dir}")
    print(f"🔍 Looking for Training directory at: {training_dir}")
    
    if not training_dir.exists():
        print(f"⚠ Expected training directory not found at {training_dir}")
        if dataset_dir.exists():
            print(f"  Available directories: {list(dataset_dir.glob('*'))}")
        else:
            print(f"  Dataset directory does not exist.")
        return False

    missing_classes = []
    for cls in expected_classes:
        class_dir = training_dir / cls
        if not class_dir.exists():
            missing_classes.append(cls)
        else:
            num_images = len(list(class_dir.glob("*.jpg"))) + len(list(class_dir.glob("*.png")))
            print(f"✓ {cls}: {num_images} images found")

    if missing_classes:
        print(f"❌ Missing classes: {missing_classes}")
        return False

    print("✓ Dataset structure verified successfully")
    return True


if __name__ == "__main__":
    print("=" * 70)
    print("BRAIN MRI DATASET DOWNLOADER")
    print("=" * 70)
    
    success = download_and_extract_dataset()
    if success:
        verify_dataset_structure()
    else:
        print("\n⚠ Dataset download incomplete. Please ensure kaggle.json is configured.")
