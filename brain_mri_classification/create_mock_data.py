import os
import numpy as np
from PIL import Image
from pathlib import Path
from config import RAW_DATA_DIR, CLASSES, IMAGE_SIZE

def generate_synthetic_dataset():
    print(f"\n⚡ GENERATING SYNTHETIC DATASET (Fallback mode)")
    print(f"  Target: {RAW_DATA_DIR}")
    
    dataset_dir = RAW_DATA_DIR / "brain-tumor-mri-dataset"
    training_dir = dataset_dir / "Training"
    
    for cls in CLASSES:
        class_dir = training_dir / cls
        class_dir.mkdir(parents=True, exist_ok=True)
        
        if len(list(class_dir.glob("*.jpg"))) > 0:
            print(f"  ✓ {cls}: Data already exists, skipping")
            continue
            
        print(f"  Generating samples for {cls}...")
        
        for i in range(20):
            if cls == "glioma":
                base_color = (200, 50, 50)
            elif cls == "meningioma":
                base_color = (50, 200, 50)
            elif cls == "pituitary":
                base_color = (50, 50, 200)
            else:
                base_color = (100, 100, 100)
                
            noise = np.random.randint(-30, 30, (IMAGE_SIZE, IMAGE_SIZE, 3))
            img_data = np.ones((IMAGE_SIZE, IMAGE_SIZE, 3)) * base_color
            img_data = np.clip(img_data + noise, 0, 255).astype(np.uint8)
            
            img = Image.fromarray(img_data)
            img.save(class_dir / f"synthetic_{cls}_{i:03d}.jpg")
            
    print("✓ Synthetic dataset generation complete.")
    return True

if __name__ == "__main__":
    generate_synthetic_dataset()
