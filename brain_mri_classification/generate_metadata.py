import warnings
import pandas as pd
import numpy as np
from pathlib import Path
from config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    METADATA_CSV,
    METADATA_FIELDS,
    RANDOM_SEED,
    CLASSES,
    SUPPRESS_WARNINGS,
    DATASET_NAME
)

if SUPPRESS_WARNINGS:
    warnings.filterwarnings("ignore")


def count_images_per_class():
    class_counts = {}
    dataset_dir = RAW_DATA_DIR / DATASET_NAME / "Training"
    
    for cls in CLASSES:
        class_dir = dataset_dir / cls
        if class_dir.exists():
            image_count = len(list(class_dir.glob("*.jpg"))) + len(list(class_dir.glob("*.png")))
            class_counts[cls] = image_count
        else:
            class_counts[cls] = 0
    
    return class_counts


def generate_synthetic_metadata():
    
    print("=" * 70)
    print("SYNTHETIC METADATA GENERATOR")
    print("=" * 70)
    print("⚠ WARNING: Data is entirely synthetic for demonstration purposes only.")
    print()
    
    np.random.seed(RANDOM_SEED)
    
    print("⏳ Counting images per class...")
    class_counts = count_images_per_class()
    
    total_images = sum(class_counts.values())
    print(f"\nClass distribution:")
    for cls, count in class_counts.items():
        print(f"  {cls:15}: {count:4} images")
    print(f"  {'Total':15}: {total_images:4} images")
    
    if total_images == 0:
        print("\n❌ No images found. Please run download_data.py first.")
        return False
    
    print(f"\n⏳ Generating synthetic metadata for {total_images} samples...")
    metadata_rows = []
    
    for cls in CLASSES:
        num_samples = class_counts[cls]
        
        ages = np.random.randint(20, 81, size=num_samples)
        sexes = np.random.randint(0, 2, size=num_samples)
        headaches = np.random.randint(0, 2, size=num_samples)
        seizure_histories = np.random.randint(0, 2, size=num_samples)
        symptom_durations = np.random.randint(1, 53, size=num_samples)
        
        for i in range(num_samples):
            metadata_rows.append({
                "class": cls,
                "age": int(ages[i]),
                "sex": int(sexes[i]),
                "headache": int(headaches[i]),
                "seizure_history": int(seizure_histories[i]),
                "symptom_duration_weeks": int(symptom_durations[i])
            })
    
    df = pd.DataFrame(metadata_rows)
    
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(METADATA_CSV, index=False)
    print(f"✓ Metadata saved to {METADATA_CSV}")
    print(f"\nMetadata shape: {df.shape}")
    print(f"\nFirst 5 rows:")
    print(df.head())
    print(f"\nStatistics:")
    print(df[METADATA_FIELDS].describe())
    
    return True


if __name__ == "__main__":
    success = generate_synthetic_metadata()
    if not success:
        print("\n⚠ Metadata generation failed.")
