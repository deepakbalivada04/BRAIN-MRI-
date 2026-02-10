import warnings
import sys
import os

if sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

if "venv" not in sys.executable.lower():
    raise RuntimeError(
        f"❌ Project must be run inside venv.\n"
        f"Current interpreter: {sys.executable}"
    )

print("✔ Running inside virtual environment:", sys.executable)

sys.path = [p for p in sys.path if "AppData\\Roaming\\Python" not in p]

import torch
import torch.nn as nn
from pathlib import Path

from config import (
    NUM_EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    DEVICE,
    BATCH_SIZE,
    OUTPUT_DIR,
    MODELS_DIR,
    SUPPRESS_WARNINGS
)
from download_data import download_and_extract_dataset, verify_dataset_structure
from generate_metadata import generate_synthetic_metadata
from dataset import get_data_loaders
from model import create_model, count_parameters
from train import Trainer
from evaluate import Evaluator
from explainability import generate_grad_cam_visualizations

if SUPPRESS_WARNINGS:
    warnings.filterwarnings("ignore")


def print_header(title):
    print("\n" + "=" * 70)
    print(f"{title:^70}")
    print("=" * 70)


def main():
    
    print_header("BRAIN MRI CLASSIFICATION PROJECT")
    print("" + "Multimodal Deep Learning Classification with Explainability".center(70))
    print()
    
    print_header("STEP 1: DATASET DOWNLOAD")
    
    print("Checking for dataset...")
    success = download_and_extract_dataset()
    if not success:
        print("\n⚠ Could not download dataset. Continuing with existing data if available...")
    
    if not verify_dataset_structure():
        print("❌ Dataset structure verification failed. Exiting.")
        return 1
    
    print_header("STEP 2: METADATA GENERATION")
    
    if not generate_synthetic_metadata():
        print("❌ Metadata generation failed. Exiting.")
        return 1
    
    print_header("STEP 3: DATA LOADING")
    
    try:
        train_loader, val_loader, test_loader, dataset_info = get_data_loaders(
            batch_size=BATCH_SIZE
        )
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return 1
    
    print_header("STEP 4: MODEL INITIALIZATION")
    
    print(f"Device: {DEVICE}")
    
    model = create_model(DEVICE)
    
    num_params = count_parameters(model)
    print(f"\n✓ Model created successfully")
    print(f"  Total parameters: {num_params:,}")
    
    print(f"\nModel Architecture:")
    print("-" * 70)
    print(model)
    
    print_header("STEP 5: TRAINING")
    
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )
    criterion = nn.CrossEntropyLoss()
    
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=DEVICE
    )
    
    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=NUM_EPOCHS
    )
    
    model_path = MODELS_DIR / "best_model.pth"
    torch.save(model.state_dict(), model_path)
    print(f"\n✓ Model saved to {model_path}")
    
    print_header("STEP 6: EVALUATION")
    
    evaluator = Evaluator(model=model, device=DEVICE)
    metrics = evaluator.evaluate(test_loader)
    
    evaluator.print_results(metrics)
    
    evaluator.plot_training_curves(history)
    evaluator.plot_confusion_matrix(metrics)
    if metrics["auc_scores"]:
        evaluator.plot_roc_curves(metrics)
    
    print_header("STEP 7: EXPLAINABILITY WITH GRAD-CAM")
    
    try:
        generate_grad_cam_visualizations(model, test_loader, num_samples=8)
    except Exception as e:
        print(f"⚠ Error generating Grad-CAM visualizations: {e}")
    
    print_header("PROJECT SUMMARY")
    
    print(f"""
✓ PROJECT COMPLETED SUCCESSFULLY

KEY RESULTS:
- Test Accuracy:        {metrics['overall_accuracy']:.4f} ({metrics['overall_accuracy']*100:.2f}%)
- Mean Confidence:      {metrics['mean_confidence']:.4f}
- Number of Classes:    4 (glioma, meningioma, pituitary, no_tumor)
- Total Samples:        {dataset_info['total_samples']}
- Model Parameters:     {num_params:,}

OUTPUT LOCATIONS:
- Trained Model:        {model_path}
- Plots:                {OUTPUT_DIR / 'plots'}
- Grad-CAM Results:     {OUTPUT_DIR / 'grad_cam'}

IMPORTANT DISCLAIMERS:
⚠ This is a PORTFOLIO project for ML/DL demonstration only.
⚠ NOT intended for medical diagnosis or clinical use.
⚠ Patient metadata is entirely SYNTHETIC.
⚠ Results should NOT be used for any medical decisions.

NEXT STEPS FOR INTERVIEW PREPARATION:
1. Review the code structure and modular design
2. Understand the multimodal architecture
3. Explain the Grad-CAM explainability approach
4. Discuss model limitations and future improvements
""")
    
    print("=" * 70)
    print("For more details, see the project documentation and code files.")
    print("=" * 70)
    
    return 0


if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n\n⚠ Interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
