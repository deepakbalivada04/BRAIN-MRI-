import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as transforms

from config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    CLASS_TO_IDX,
    METADATA_CSV,
    BATCH_SIZE,
    NUM_WORKERS,
    SUPPRESS_WARNINGS,
    RANDOM_SEED,
    DATASET_NAME
)

if SUPPRESS_WARNINGS:
    warnings.filterwarnings("ignore")


class BrainMRIDataset(Dataset):
    
    def __init__(self, image_paths, labels, metadata_df, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.metadata_df = metadata_df
        self.transform = transform
        
        assert len(image_paths) == len(labels), "Image count must match label count"
        assert len(image_paths) == len(metadata_df), "Images must match metadata count"
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert("RGB")
        
        if self.transform:
            image = self.transform(image)
        else:
            image = transforms.ToTensor()(image)
        
        label = self.labels[idx]
        
        metadata_row = self.metadata_df.iloc[idx]
        
        features = metadata_row[["age", "sex", "headache", "seizure_history", "symptom_duration_weeks"]].values
        
        features = pd.to_numeric(features, errors='coerce')
        
        features = np.nan_to_num(features, nan=0.0)
        
        features = features.astype(np.float32)
        
        metadata_features = torch.from_numpy(features)
        
        return {
            "image": image,
            "metadata": metadata_features,
            "label": torch.tensor(label, dtype=torch.long)
        }


def collect_image_paths_and_labels():
    image_paths = []
    labels = []
    
    dataset_dir = RAW_DATA_DIR / DATASET_NAME / "Training"
    print(f"🔍 Collecting images from: {dataset_dir}")
    
    for class_name, class_idx in CLASS_TO_IDX.items():
        class_dir = dataset_dir / class_name
        
        if not class_dir.exists():
            print(f"⚠ Class directory not found: {class_dir}")
            continue
        
        image_files = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
        
        for img_file in image_files:
            image_paths.append(str(img_file))
            labels.append(class_idx)
    
    return image_paths, labels


def get_data_loaders(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
    print("⏳ Collecting image paths and labels...")
    image_paths, labels = collect_image_paths_and_labels()
    
    if len(image_paths) == 0:
        raise FileNotFoundError("No images found. Please run download_data.py first.")
    
    print(f"✓ Collected {len(image_paths)} images")
    
    if not METADATA_CSV.exists():
        raise FileNotFoundError(f"Metadata CSV not found at {METADATA_CSV}. Please run generate_metadata.py first.")
    
    metadata_df = pd.read_csv(METADATA_CSV)
    print(f"✓ Loaded metadata with shape {metadata_df.shape}")
    
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.3),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
    
    val_test_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
    
    full_dataset = BrainMRIDataset(
        image_paths=image_paths,
        labels=labels,
        metadata_df=metadata_df,
        transform=None
    )
    
    dataset_size = len(full_dataset)
    train_size = int(0.70 * dataset_size)
    val_size = int(0.15 * dataset_size)
    test_size = dataset_size - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(RANDOM_SEED)
    )
    
    class SubsetWrapper(torch.utils.data.Dataset):
        def __init__(self, subset, transform=None):
            self.subset = subset
            self.transform = transform
            
        def __getitem__(self, index):
            if torch.is_tensor(index):
                index = index.tolist()
            
            if isinstance(index, list):
                return [self.__getitem__(i) for i in index]
            
            index = int(index)
            
            original_idx = int(self.subset.indices[index])
            original_dataset = self.subset.dataset
            
            image_path = original_dataset.image_paths[original_idx]
            label = original_dataset.labels[original_idx]
            metadata_row = original_dataset.metadata_df.iloc[original_idx]
            
            metadata_row = original_dataset.metadata_df.iloc[original_idx]
            
            pil_image = Image.open(image_path).convert("RGB")
            
            if self.transform:
                image = self.transform(pil_image)
            else:
                image = transforms.ToTensor()(pil_image)
                
            features = metadata_row[["age", "sex", "headache", "seizure_history", "symptom_duration_weeks"]].values
            
            features = pd.to_numeric(features, errors='coerce')
            
            features = np.nan_to_num(features, nan=0.0)
            
            features = features.astype(np.float32)
            
            metadata_features = torch.from_numpy(features)
            
            return {
                "image": image,
                "metadata": metadata_features,
                "label": torch.tensor(label, dtype=torch.long)
            }
        
        def __len__(self):
            return len(self.subset)

    train_dataset = SubsetWrapper(train_dataset, transform=train_transform)
    val_dataset = SubsetWrapper(val_dataset, transform=val_test_transform)
    test_dataset = SubsetWrapper(test_dataset, transform=val_test_transform)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    dataset_info = {
        "total_samples": dataset_size,
        "train_samples": train_size,
        "val_samples": val_size,
        "test_samples": test_size,
        "image_paths": image_paths,
        "labels": labels
    }
    
    print(f"\nDataset split:")
    print(f"  Train: {train_size} samples")
    print(f"  Val:   {val_size} samples")
    print(f"  Test:  {test_size} samples")
    
    return train_loader, val_loader, test_loader, dataset_info
