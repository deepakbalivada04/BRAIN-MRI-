import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = Path("D:/tumour.mri")
RAW_DATA_DIR = DATA_DIR
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUT_DIR / "plots"
GRAD_CAM_DIR = OUTPUT_DIR / "grad_cam"
MODELS_DIR = OUTPUT_DIR / "models"

for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, PLOTS_DIR, GRAD_CAM_DIR, MODELS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

KAGGLE_DATASET = "masoudnickparvar/brain-tumor-mri-dataset"
DATASET_NAME = "mri_dataset"
IMAGE_SIZE = 224
CLASSES = ["glioma", "meningioma", "pituitary", "notumor"]
NUM_CLASSES = len(CLASSES)
CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(CLASSES)}
IDX_TO_CLASS = {idx: cls for cls, idx in CLASS_TO_IDX.items()}

METADATA_CSV = PROCESSED_DATA_DIR / "patient_metadata.csv"
METADATA_FIELDS = ["age", "sex", "headache", "seizure_history", "symptom_duration_weeks"]
RANDOM_SEED = 42

IMAGE_EMBEDDING_DIM = 512
METADATA_EMBEDDING_DIM = 64
FUSION_HIDDEN_DIM = 256
DROPOUT_RATE = 0.3

DEBUG_MODE = True

if DEBUG_MODE:
    NUM_EPOCHS = 5
    print(f"⚠ DEBUG MODE ACTIVE: Training for only {NUM_EPOCHS} epochs")
else:
    NUM_EPOCHS = 50

BATCH_SIZE = 32
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
NUM_WORKERS = 0

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"

SUPPRESS_WARNINGS = True
