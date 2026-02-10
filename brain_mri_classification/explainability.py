import warnings
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from config import GRAD_CAM_DIR, IDX_TO_CLASS, SUPPRESS_WARNINGS

if SUPPRESS_WARNINGS:
    warnings.filterwarnings("ignore")


class GradCAM:
    
    def __init__(self, model, target_layer_name="layer4"):
        self.model = model
        self.target_layer_name = target_layer_name
        self.gradients = None
        self.activations = None
        self.hooks = []
        
        self._register_hooks()
    
    def _register_hooks(self):
        image_branch = self.model.image_branch.resnet
        target_layer = getattr(image_branch, self.target_layer_name)
        
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        forward_handle = target_layer.register_forward_hook(forward_hook)
        backward_handle = target_layer.register_full_backward_hook(backward_hook)
        
        self.hooks.append(forward_handle)
        self.hooks.append(backward_handle)
    
    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
    
    def generate_heatmap(self, image, metadata, target_class, normalize=True):
        self.model.eval()
        
        logits = self.model(image, metadata)
        target_logit = logits[0, target_class]
        
        self.model.zero_grad()
        target_logit.backward()
        
        gradients = self.gradients[0]
        activations = self.activations[0]
        
        weights = gradients.mean(dim=(1, 2))
        
        cam = (weights.view(-1, 1, 1) * activations).sum(dim=0)
        
        cam = F.relu(cam)
        
        if normalize:
            cam_min = cam.min()
            cam_max = cam.max()
            if cam_max - cam_min > 0:
                cam = (cam - cam_min) / (cam_max - cam_min)
        
        return cam.cpu().numpy()
    
    @staticmethod
    def overlay_heatmap(image_np, heatmap, alpha=0.4, colormap="jet"):
        if image_np.max() > 1:
            image_np = image_np / 255.0
        
        if heatmap.shape != image_np.shape[:2]:
            heatmap_resized = np.zeros(image_np.shape[:2])
            scale_y = image_np.shape[0] / heatmap.shape[0]
            scale_x = image_np.shape[1] / heatmap.shape[1]
            for i in range(image_np.shape[0]):
                for j in range(image_np.shape[1]):
                    hi = min(int(i / scale_y), heatmap.shape[0] - 1)
                    hj = min(int(j / scale_x), heatmap.shape[1] - 1)
                    heatmap_resized[i, j] = heatmap[hi, hj]
            heatmap = heatmap_resized
        
        cmap = plt.get_cmap(colormap)
        heatmap_colored = cmap(heatmap)[:, :, :3]
        
        overlay = (1 - alpha) * image_np + alpha * heatmap_colored
        
        return overlay
    
    @staticmethod
    def visualize_grad_cam(
        image_np,
        heatmap,
        predicted_class,
        confidence,
        save_path=None,
        title=None
    ):
        overlay = GradCAM.overlay_heatmap(image_np, heatmap)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(image_np)
        axes[0].set_title("Original Image", fontsize=12, fontweight="bold")
        axes[0].axis("off")
        
        im = axes[1].imshow(heatmap, cmap="jet")
        axes[1].set_title("Grad-CAM Heatmap", fontsize=12, fontweight="bold")
        axes[1].axis("off")
        plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
        
        axes[2].imshow(overlay)
        axes[2].set_title("Overlay", fontsize=12, fontweight="bold")
        axes[2].axis("off")
        
        if title is None:
            title = f"Grad-CAM Visualization\nPredicted: {predicted_class} (Confidence: {confidence:.2%})"
        fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=200, bbox_inches="tight")
            print(f"✓ Grad-CAM visualization saved to {save_path}")
        
        plt.close()


def generate_grad_cam_visualizations(model, test_loader, num_samples=8):
    print("\n" + "=" * 70)
    print("GENERATING GRAD-CAM VISUALIZATIONS")
    print("=" * 70)
    
    device = next(model.parameters()).device
    grad_cam = GradCAM(model)
    
    model.eval()
    
    sample_count = 0
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            if sample_count >= num_samples:
                break
            
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            
            for i in range(images.shape[0]):
                if sample_count >= num_samples:
                    break
                
                single_image = images[i:i+1]
                single_metadata = batch["metadata"][i:i+1].to(device)
                true_label = labels[i].item()
                
                with torch.no_grad():
                    logits = model(single_image, single_metadata)
                    probs = torch.softmax(logits, dim=1)
                    confidence, pred_class = torch.max(probs, dim=1)
                    confidence = confidence.item()
                    pred_class = pred_class.item()
                
                if pred_class != true_label:
                    sample_count += 1
                    continue
                
                heatmap = grad_cam.generate_heatmap(
                    single_image,
                    single_metadata,
                    target_class=pred_class,
                    normalize=True
                )
                
                image_np = single_image[0].cpu().numpy()
                image_np = np.transpose(image_np, (1, 2, 0))
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                image_np = (image_np * std + mean).clip(0, 1)
                
                save_path = GRAD_CAM_DIR / f"grad_cam_sample_{sample_count:02d}.png"
                pred_class_name = IDX_TO_CLASS[pred_class]
                
                GradCAM.visualize_grad_cam(
                    image_np,
                    heatmap,
                    predicted_class=pred_class_name,
                    confidence=confidence,
                    save_path=save_path,
                    title=f"Grad-CAM Visualization\nPredicted: {pred_class_name} (Confidence: {confidence:.2%})"
                )
                
                sample_count += 1
    
    grad_cam.remove_hooks()
    print(f"✓ Generated {sample_count} Grad-CAM visualizations")
