import torch
import numpy as np
from pathlib import Path


def set_random_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"✓ Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("✓ Using CPU")
    return device


def create_directories(base_dir):
    directories = [
        base_dir / "data" / "raw",
        base_dir / "data" / "processed",
        base_dir / "outputs" / "plots",
        base_dir / "outputs" / "grad_cam",
        base_dir / "outputs" / "models"
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    
    return True
