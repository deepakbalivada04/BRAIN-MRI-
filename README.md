# Brain MRI Classification - Explainable Multimodal Deep Learning

A professional-grade machine learning portfolio project showcasing advanced deep learning techniques for brain tumor classification using MRI images.

## Project Overview

This project demonstrates expertise in:
- **Deep Learning Architecture**: Multimodal CNN+MLP fusion
- **Medical Imaging**: Processing brain MRI scans  
- **Model Explainability**: Grad-CAM visualization
- **Production Code Quality**: Modular, well-documented design
- **Scientific Evaluation**: Comprehensive metrics and visualizations

### ⚠️ IMPORTANT DISCLAIMERS

- **NOT for clinical use**: This is a portfolio/educational project only
- **No medical diagnosis**: Results are for demonstration purposes
- **Synthetic metadata**: Patient data is entirely synthetic
- **Resume project**: Built to showcase ML/DL capabilities

---

## Project Structure

```
brain_mri_classification/
├── config.py                  # Configuration & constants
├── download_data.py          # Kaggle dataset downloader
├── generate_metadata.py      # Synthetic patient metadata generation
├── dataset.py                # PyTorch Dataset & DataLoader
├── model.py                  # Multimodal CNN/MLP architecture
├── train.py                  # Training pipeline
├── evaluate.py               # Evaluation metrics & plots
├── explainability.py         # Grad-CAM implementation
├── main.py                   # Main orchestration script
├── utils.py                  # Utility functions
├── requirements.txt          # Dependencies
├── README.md                 # This file
├── data/
│   ├── raw/                 # Downloaded Kaggle dataset
│   └── processed/           # Processed data & metadata
└── outputs/
    ├── plots/               # Evaluation plots
    ├── grad_cam/            # Grad-CAM visualizations
    └── models/              # Trained models
```

---

## Setup Instructions

### Prerequisites
- Python 3.10+
- CUDA 11.8+ (optional, for GPU acceleration)
- ~15 GB disk space for dataset
- Kaggle API credentials

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Kaggle API

Download `kaggle.json` from [https://www.kaggle.com/account](https://www.kaggle.com/account):

```bash
# Windows
mkdir %USERPROFILE%\.kaggle
# Copy kaggle.json to %USERPROFILE%\.kaggle\

# Linux/Mac
mkdir ~/.kaggle
# Copy kaggle.json to ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

---

## Usage

### Quick Start

```bash
python main.py
```

This will automatically:
1. Download the Brain MRI dataset from Kaggle
2. Verify dataset structure
3. Generate synthetic patient metadata
4. Load and preprocess images
5. Train the multimodal classifier
6. Evaluate on test set
7. Generate Grad-CAM visualizations

### Step-by-Step (Manual)

```bash
# 1. Download dataset
python download_data.py

# 2. Generate synthetic metadata
python generate_metadata.py

# 3. Train the model
python main.py
```

---

## Model Architecture

### Image Branch
- **Backbone**: ResNet18 (pretrained on ImageNet)
- **Output**: 512-dim image embedding
- **Purpose**: Extract visual features from MRI images

### Metadata Branch
- **Type**: Multi-layer perceptron (MLP)
- **Layers**: Input(5) → Linear(128) → Linear(64) → Output(64)
- **Activations**: ReLU + BatchNorm + Dropout
- **Purpose**: Process patient metadata (age, sex, symptoms)

### Fusion Layer
- **Method**: Concatenation + FC layers
- **Input**: [image_embedding (512) + metadata_embedding (64)]
- **Hidden**: 256 dimensions
- **Output**: 4-class softmax

### Architecture Diagram

```
    Images (224×224×3)          Metadata (5 features)
            ↓                            ↓
        ResNet18                       MLP
            ↓                            ↓
    Image Embedding (512)    Metadata Embedding (64)
            ↓                            ↓
            └────── Concatenation ──────┘
                        ↓
                  FC Layers (256)
                        ↓
                  Classification (4)
                        ↓
                    Softmax
                        ↓
                Class Prediction
```

---

## Dataset Information

### Source
- **Dataset**: "Brain MRI Images for Brain Tumor Classification" (Kaggle)
- **Classes**: 4 tumor types
  - Glioma (aggressive)
  - Meningioma (benign)
  - Pituitary (rare)
  - No tumor (control)

### Preprocessing
- Resize: 224×224 pixels
- Normalization: ImageNet mean and std
- Augmentation: Random flip (30%), rotation (15°), color jitter
- Train/Val/Test split: 70/15/15

---

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Batch Size | 32 |
| Epochs | 50 |
| Optimizer | Adam |
| Learning Rate | 1e-3 |
| Weight Decay | 1e-4 |
| Loss Function | CrossEntropyLoss |
| Dropout | 0.3 |

---

## Evaluation Metrics

The project computes:

1. **Overall Accuracy**: Classification accuracy on test set
2. **Per-Class Metrics**: Sensitivity (recall) for each tumor type
3. **ROC-AUC**: One-vs-rest curves for all classes
4. **Confusion Matrix**: Prediction distribution
5. **Confidence**: Mean probability of top prediction

### Output Visualizations
- Training/validation loss and accuracy curves
- Confusion matrix (normalized)
- ROC curves (one-vs-rest)
- Grad-CAM heatmaps

---

## Explainability: Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping) identifies which image regions influenced the model's prediction.

### How it Works

1. **Forward Pass**: Image → Model → Prediction
2. **Backward Pass**: Compute gradients of prediction w.r.t. CNN activations
3. **Weighted Combination**: Weight activations by gradients
4. **Visualization**: Overlay heatmap on original image

### Interpretation

- **Red/Hot regions**: Important for classification
- **Blue/Cool regions**: Less influential
- **Dark regions**: No significant contribution

### Example Output

Three visualizations are generated for each sample:
1. Original MRI image
2. Grad-CAM heatmap
3. Overlay of heatmap on image

---

## Key Features & Interview Talking Points

### 1. Multimodal Learning
- Combines two different data types (images + tabular data)
- Demonstrates understanding of fusion techniques
- Practical real-world approach

### 2. Production Code Quality
- **Modular design**: Separate modules for data, model, training
- **Configuration management**: Centralized config.py
- **Error handling**: Graceful failures and informative messages
- **Documentation**: Comprehensive docstrings
- **Reproducibility**: Fixed random seeds

### 3. Deep Learning Best Practices
- **Transfer learning**: Pretrained ResNet18
- **Data augmentation**: Reduces overfitting
- **Batch normalization**: Stabilizes training
- **Dropout regularization**: Prevents overfitting
- **Early stopping via best model**: Avoids overtraining

### 4. Model Interpretability
- Grad-CAM for visual explanations
- Makes predictions understandable
- Critical for medical applications

### 5. Comprehensive Evaluation
- Multiple metrics (not just accuracy)
- Train/val/test split from the start
- Class-wise performance analysis
- Proper one-vs-rest ROC-AUC

---

## Code Walkthrough (Interview Guide)

### 1. Data Pipeline
- **File**: [dataset.py](dataset.py)
- **Key Points**: 
  - Custom PyTorch Dataset class
  - Proper train/val/test splitting
  - Data augmentation strategy

### 2. Model Architecture
- **File**: [model.py](model.py)
- **Key Points**:
  - Two separate branches for multimodal fusion
  - Why ImageNet pretraining helps
  - Embedding dimension choices

### 3. Training Loop
- **File**: [train.py](train.py)
- **Key Points**:
  - Standard PyTorch training pattern
  - Loss tracking and metrics
  - Best model selection

### 4. Evaluation
- **File**: [evaluate.py](evaluate.py)
- **Key Points**:
  - Multiple evaluation metrics
  - Visualization generation
  - No data leakage (proper train/test separation)

### 5. Explainability
- **File**: [explainability.py](explainability.py)
- **Key Points**:
  - Grad-CAM implementation from scratch
  - Hook mechanism for feature extraction
  - Visualization overlay technique

---

## Performance Expectations

Expected metrics (varies with dataset size):
- **Accuracy**: 70-85% (baseline for MRI dataset)
- **AUC**: 0.85-0.95 per class
- **Training Time**: 10-30 minutes (GPU), 1-3 hours (CPU)

*Note: Performance depends on dataset size and training configuration*

---

## Common Issues & Solutions

### Issue: "kaggle.json not found"
**Solution**: Ensure kaggle.json is in your home directory under `.kaggle`

### Issue: "No images found"
**Solution**: Dataset download failed. Check internet connection and Kaggle credentials

### Issue: Out of Memory (OOM)
**Solution**: Reduce `BATCH_SIZE` in config.py

### Issue: Slow training on CPU
**Solution**: Use GPU if available (CUDA should auto-detect)

---

## Limitations & Future Improvements

### Current Limitations
- Limited to 224×224 image resolution
- Synthetic metadata (not real patient data)
- Single model architecture
- No ensemble methods

### Future Enhancements
- Multi-scale image processing
- Attention mechanisms
- 3D volumetric analysis (medical imaging standard)
- Model ensemble for better performance
- Uncertainty quantification
- 10-fold cross-validation

---

## Technical Stack

| Component | Tools |
|-----------|-------|
| Deep Learning | PyTorch 2.1 |
| Computer Vision | torchvision, PIL |
| Data Processing | NumPy, Pandas, scikit-learn |
| Visualization | Matplotlib |
| Data Source | Kaggle API |

---

## References & Learning Resources

### Key Papers
- ResNet: "Deep Residual Learning..." (He et al., 2015)
- Grad-CAM: "Grad-CAM: Visual Explanations..." (Selvaraju et al., 2016)
- Transfer Learning: "A survey on Transfer Learning" (Tan et al., 2018)

### Useful Links
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Kaggle Datasets](https://kaggle.com/datasets)
- [Grad-CAM Paper](https://arxiv.org/pdf/1610.02055.pdf)

---

## Author Notes

This project was built with the following principles:
1. **Clarity**: Easy to understand for both technical and non-technical audiences
2. **Correctness**: Follows ML best practices and avoids common pitfalls
3. **Completeness**: Covers the full ML pipeline from data to interpretation
4. **Professionalism**: Production-ready code quality

Perfect for demonstrating:
- Deep learning expertise
- Medical imaging understanding
- Clean code practices
- Model interpretation skills
- Full ML project ownership

---

## License

This project is provided as-is for educational and portfolio purposes.

---

**Last Updated**: February 2026  
**Project Status**: Complete  
**Version**: 1.0
