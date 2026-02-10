import warnings
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report
)
from sklearn.preprocessing import label_binarize
from tqdm import tqdm
from config import (
    DEVICE,
    IDX_TO_CLASS,
    NUM_CLASSES,
    PLOTS_DIR,
    SUPPRESS_WARNINGS
)

if SUPPRESS_WARNINGS:
    warnings.filterwarnings("ignore")


class Evaluator:
    
    def __init__(self, model, device=DEVICE):
        self.model = model
        self.device = device
        self.predictions = None
        self.probabilities = None
        self.ground_truth = None
    
    def evaluate(self, test_loader):
        self.model.eval()
        
        all_predictions = []
        all_probabilities = []
        all_labels = []
        
        print("\n" + "=" * 70)
        print("EVALUATING ON TEST SET")
        print("=" * 70)
        
        with torch.no_grad():
            progress_bar = tqdm(test_loader, desc="Evaluating", leave=False)
            
            for batch in progress_bar:
                images = batch["image"].to(self.device)
                metadata = batch["metadata"].to(self.device)
                labels = batch["label"].to(self.device)
                
                logits = self.model(images, metadata)
                probabilities = torch.softmax(logits, dim=1)
                _, predictions = torch.max(logits, 1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        self.predictions = np.array(all_predictions)
        self.probabilities = np.array(all_probabilities)
        self.ground_truth = np.array(all_labels)
        
        metrics = self._compute_metrics()
        
        return metrics
    
    def _compute_metrics(self):
        metrics = {}
        
        accuracy = accuracy_score(self.ground_truth, self.predictions)
        metrics["overall_accuracy"] = accuracy
        
        cm = confusion_matrix(self.ground_truth, self.predictions, labels=range(NUM_CLASSES))
        metrics["confusion_matrix"] = cm
        
        sensitivities = []
        for i in range(NUM_CLASSES):
            TP = cm[i, i]
            FN = cm[i, :].sum() - TP
            sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0
            sensitivities.append(sensitivity)
        metrics["sensitivities"] = sensitivities
        
        try:
            y_bin = label_binarize(self.ground_truth, classes=range(NUM_CLASSES))
            auc_scores = []
            for i in range(NUM_CLASSES):
                auc = roc_auc_score(y_bin[:, i], self.probabilities[:, i])
                auc_scores.append(auc)
            metrics["auc_scores"] = auc_scores
            metrics["mean_auc"] = np.mean(auc_scores)
        except Exception as e:
            print(f"⚠ Could not compute ROC-AUC: {e}")
            metrics["auc_scores"] = []
            metrics["mean_auc"] = 0.0
        
        confidence = self.probabilities.max(axis=1).mean()
        metrics["mean_confidence"] = confidence
        
        return metrics
    
    def print_results(self, metrics):
        print(f"\n{'EVALUATION RESULTS':^70}")
        print("=" * 70)
        print(f"Overall Accuracy: {metrics['overall_accuracy']:.4f}")
        print(f"Mean Confidence:  {metrics['mean_confidence']:.4f}")
        if metrics["auc_scores"]:
            print(f"Mean ROC-AUC:     {metrics['mean_auc']:.4f}")
        print()
        
        print("Per-Class Metrics:")
        print("-" * 70)
        for i, class_name in IDX_TO_CLASS.items():
            print(f"{class_name:15} | Sensitivity: {metrics['sensitivities'][i]:.4f}", end="")
            if metrics["auc_scores"]:
                print(f" | AUC: {metrics['auc_scores'][i]:.4f}")
            else:
                print()
        print()
    
    def plot_confusion_matrix(self, metrics, save_path=None):
        if save_path is None:
            save_path = PLOTS_DIR / "confusion_matrix.png"
        
        cm = metrics["confusion_matrix"]
        
        cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        im = ax.imshow(cm_normalized, interpolation="nearest", cmap=plt.cm.Blues)
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Normalized Count", rotation=270, labelpad=20)
        
        tick_marks = np.arange(NUM_CLASSES)
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xticklabels([IDX_TO_CLASS[i] for i in range(NUM_CLASSES)], rotation=45, ha="right")
        ax.set_yticklabels([IDX_TO_CLASS[i] for i in range(NUM_CLASSES)])
        
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                text = ax.text(
                    j, i, f"{cm[i, j]}\n({cm_normalized[i, j]:.2f})",
                    ha="center", va="center",
                    color="white" if cm_normalized[i, j] > 0.5 else "black",
                    fontsize=10
                )
        
        ax.set_ylabel("True Label", fontsize=12)
        ax.set_xlabel("Predicted Label", fontsize=12)
        ax.set_title("Confusion Matrix (Normalized)", fontsize=14, fontweight="bold")
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"✓ Confusion matrix saved to {save_path}")
        plt.close()
    
    def plot_roc_curves(self, metrics, save_path=None):
        if not metrics["auc_scores"]:
            print("⚠ Cannot plot ROC curves without AUC scores")
            return
        
        if save_path is None:
            save_path = PLOTS_DIR / "roc_curves.png"
        
        y_bin = label_binarize(self.ground_truth, classes=range(NUM_CLASSES))
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        for i in range(NUM_CLASSES):
            fpr, tpr, _ = roc_curve(y_bin[:, i], self.probabilities[:, i])
            auc = metrics["auc_scores"][i]
            ax.plot(
                fpr, tpr,
                label=f"{IDX_TO_CLASS[i]} (AUC = {auc:.3f})",
                linewidth=2
            )
        
        ax.plot([0, 1], [0, 1], "k--", linewidth=2, label="Random Classifier")
        
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title("ROC Curves (One-vs-Rest)", fontsize=14, fontweight="bold")
        ax.legend(loc="lower right", fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"✓ ROC curves saved to {save_path}")
        plt.close()
    
    def plot_training_curves(self, history, save_path=None):
        if save_path is None:
            save_path = PLOTS_DIR / "training_curves.png"
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        ax1.plot(history["train_losses"], label="Train Loss", linewidth=2)
        ax1.plot(history["val_losses"], label="Validation Loss", linewidth=2)
        ax1.set_xlabel("Epoch", fontsize=12)
        ax1.set_ylabel("Loss", fontsize=12)
        ax1.set_title("Training and Validation Loss", fontsize=12, fontweight="bold")
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(history["train_accuracies"], label="Train Accuracy", linewidth=2)
        ax2.plot(history["val_accuracies"], label="Validation Accuracy", linewidth=2)
        ax2.set_xlabel("Epoch", fontsize=12)
        ax2.set_ylabel("Accuracy (%)", fontsize=12)
        ax2.set_title("Training and Validation Accuracy", fontsize=12, fontweight="bold")
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"✓ Training curves saved to {save_path}")
        plt.close()
