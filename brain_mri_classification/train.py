import warnings
import torch
import torch.nn as nn
from tqdm import tqdm
from config import DEVICE, SUPPRESS_WARNINGS

if SUPPRESS_WARNINGS:
    warnings.filterwarnings("ignore")


class Trainer:
    
    def __init__(self, model, optimizer, criterion, device=DEVICE):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
    
    def train_epoch(self, train_loader):
        self.model.train()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        progress_bar = tqdm(
            train_loader,
            desc="Training",
            leave=False,
            disable=False
        )
        
        for batch in progress_bar:
            images = batch["image"].to(self.device)
            metadata = batch["metadata"].to(self.device)
            labels = batch["label"].to(self.device)
            
            self.optimizer.zero_grad()
            logits = self.model(images, metadata)
            loss = self.criterion(logits, labels)
            
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            _, predictions = torch.max(logits, 1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            
            batch_acc = 100 * (predictions == labels).sum().item() / labels.size(0)
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{batch_acc:.2f}%"})
        
        epoch_loss = total_loss / len(train_loader)
        epoch_accuracy = 100 * correct / total
        
        self.train_losses.append(epoch_loss)
        self.train_accuracies.append(epoch_accuracy)
        
        return epoch_loss, epoch_accuracy
    
    def validate(self, val_loader):
        self.model.eval()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            progress_bar = tqdm(
                val_loader,
                desc="Validation",
                leave=False,
                disable=False
            )
            
            for batch in progress_bar:
                images = batch["image"].to(self.device)
                metadata = batch["metadata"].to(self.device)
                labels = batch["label"].to(self.device)
                
                logits = self.model(images, metadata)
                loss = self.criterion(logits, labels)
                
                total_loss += loss.item()
                _, predictions = torch.max(logits, 1)
                correct += (predictions == labels).sum().item()
                total += labels.size(0)
                
                batch_acc = 100 * (predictions == labels).sum().item() / labels.size(0)
                progress_bar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{batch_acc:.2f}%"})
        
        epoch_loss = total_loss / len(val_loader)
        epoch_accuracy = 100 * correct / total
        
        self.val_losses.append(epoch_loss)
        self.val_accuracies.append(epoch_accuracy)
        
        return epoch_loss, epoch_accuracy
    
    def fit(self, train_loader, val_loader, num_epochs):
        print("=" * 70)
        print("STARTING TRAINING")
        print("=" * 70)
        
        best_val_accuracy = 0.0
        best_model_state = None
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print("-" * 70)
            
            train_loss, train_acc = self.train_epoch(train_loader)
            
            val_loss, val_acc = self.validate(val_loader)
            
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
            
            if val_acc > best_val_accuracy:
                best_val_accuracy = val_acc
                best_model_state = self.model.state_dict().copy()
                print("✓ New best model saved")
        
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
            print(f"\n✓ Restored best model with val accuracy: {best_val_accuracy:.2f}%")
        
        return {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "train_accuracies": self.train_accuracies,
            "val_accuracies": self.val_accuracies,
            "best_val_accuracy": best_val_accuracy
        }
