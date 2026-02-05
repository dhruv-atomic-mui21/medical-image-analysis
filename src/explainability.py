"""
Model Explainability Module
GradCAM and related visualization techniques for medical image analysis.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple, Union
import cv2


class GradCAMExplainer:
    """
    GradCAM implementation for explaining CNN predictions.
    
    Generates visual explanations by computing gradient-weighted
    class activation maps.
    """
    
    def __init__(
        self,
        model: nn.Module,
        target_layer: Optional[nn.Module] = None,
        device: str = 'cuda'
    ):
        """
        Initialize GradCAM explainer.
        
        Args:
            model: The neural network model
            target_layer: Layer to compute CAM for (defaults to last conv layer)
            device: Device to use
        """
        self.model = model.to(device)
        self.device = device
        self.model.eval()
        
        # Find target layer if not specified
        if target_layer is None:
            self.target_layer = self._find_last_conv_layer()
        else:
            self.target_layer = target_layer
            
        # Storage for gradients and activations
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self._register_hooks()
        
    def _find_last_conv_layer(self) -> nn.Module:
        """Find the last convolutional layer in the model."""
        last_conv = None
        for module in self.model.modules():
            if isinstance(module, nn.Conv2d):
                last_conv = module
        if last_conv is None:
            raise ValueError("No convolutional layer found in model")
        return last_conv
    
    def _register_hooks(self):
        """Register forward and backward hooks."""
        def forward_hook(module, input, output):
            self.activations = output.detach()
            
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
            
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)
        
    def generate_cam(
        self,
        image: torch.Tensor,
        target_class: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate GradCAM heatmap.
        
        Args:
            image: Input image tensor [1, C, H, W]
            target_class: Target class index (None for predicted class)
            
        Returns:
            Heatmap as numpy array [H, W]
        """
        self.model.zero_grad()
        image = image.to(self.device)
        image.requires_grad = True
        
        # Forward pass
        output = self.model(image)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
            
        # Backward pass
        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)
        
        # Compute weights
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        
        # Compute weighted combination
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        
        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        # Resize to input size
        cam = F.interpolate(
            cam,
            size=image.shape[2:],
            mode='bilinear',
            align_corners=False
        )
        
        return cam.squeeze().cpu().numpy()
    
    def visualize(
        self,
        image: Union[torch.Tensor, np.ndarray, Image.Image],
        target_class: Optional[int] = None,
        alpha: float = 0.5,
        colormap: str = 'jet',
        show: bool = True,
        save_path: Optional[str] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate and visualize GradCAM overlay.
        
        Args:
            image: Input image
            target_class: Target class for CAM
            alpha: Overlay transparency
            colormap: Matplotlib colormap for heatmap
            show: Whether to display the figure
            save_path: Path to save the visualization
            
        Returns:
            Tuple of (original_image, overlay_image)
        """
        # Prepare image tensor
        if isinstance(image, Image.Image):
            original = np.array(image)
            from torchvision import transforms
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
            image_tensor = transform(image).unsqueeze(0)
        elif isinstance(image, np.ndarray):
            original = image
            from torchvision import transforms
            image = Image.fromarray(image)
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
            image_tensor = transform(image).unsqueeze(0)
        else:
            image_tensor = image
            # Denormalize for visualization
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            original = (image * std + mean).squeeze().permute(1, 2, 0).numpy()
            original = (original * 255).astype(np.uint8)
            
        # Generate CAM
        cam = self.generate_cam(image_tensor, target_class)
        
        # Create heatmap
        heatmap = plt.get_cmap(colormap)(cam)[:, :, :3]
        heatmap = (heatmap * 255).astype(np.uint8)
        
        # Resize original to match CAM
        if original.shape[:2] != cam.shape:
            original_resized = cv2.resize(original, (cam.shape[1], cam.shape[0]))
        else:
            original_resized = original
            
        # Create overlay
        overlay = cv2.addWeighted(
            original_resized, 1 - alpha,
            heatmap, alpha, 0
        )
        
        if show or save_path:
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            axes[0].imshow(original_resized)
            axes[0].set_title('Original Image')
            axes[0].axis('off')
            
            axes[1].imshow(cam, cmap=colormap)
            axes[1].set_title('GradCAM Heatmap')
            axes[1].axis('off')
            
            axes[2].imshow(overlay)
            axes[2].set_title('Overlay')
            axes[2].axis('off')
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                
            if show:
                plt.show()
            else:
                plt.close()
                
        return original_resized, overlay


class GradCAMPlusPlus(GradCAMExplainer):
    """GradCAM++ for improved localization."""
    
    def generate_cam(
        self,
        image: torch.Tensor,
        target_class: Optional[int] = None
    ) -> np.ndarray:
        """Generate GradCAM++ heatmap."""
        self.model.zero_grad()
        image = image.to(self.device)
        image.requires_grad = True
        
        # Forward pass
        output = self.model(image)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
            
        # Backward pass
        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)
        
        # Compute alpha (GradCAM++ weights)
        gradients = self.gradients
        activations = self.activations
        
        gradients_power_2 = gradients ** 2
        gradients_power_3 = gradients ** 3
        
        sum_activations = activations.sum(dim=(2, 3), keepdim=True)
        
        alpha_num = gradients_power_2
        alpha_denom = 2 * gradients_power_2 + sum_activations * gradients_power_3
        alpha_denom = torch.where(
            alpha_denom != 0,
            alpha_denom,
            torch.ones_like(alpha_denom)
        )
        
        alpha = alpha_num / alpha_denom
        
        weights = (alpha * F.relu(gradients)).sum(dim=(2, 3), keepdim=True)
        
        # Compute CAM
        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        
        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        # Resize
        cam = F.interpolate(
            cam,
            size=image.shape[2:],
            mode='bilinear',
            align_corners=False
        )
        
        return cam.squeeze().cpu().numpy()


class AttentionRollout:
    """
    Attention rollout for Vision Transformers.
    Computes attention flow through transformer layers.
    """
    
    def __init__(self, model: nn.Module, head_fusion: str = 'mean'):
        """
        Initialize attention rollout.
        
        Args:
            model: Vision Transformer model
            head_fusion: How to combine attention heads ('mean', 'max', 'min')
        """
        self.model = model
        self.head_fusion = head_fusion
        
    def get_attention_maps(
        self,
        image: torch.Tensor
    ) -> List[torch.Tensor]:
        """Extract attention maps from all layers."""
        attention_maps = []
        
        def hook_fn(module, input, output):
            # Assuming output is (attn_output, attn_weights)
            if isinstance(output, tuple) and len(output) > 1:
                attention_maps.append(output[1])
                
        hooks = []
        for module in self.model.modules():
            if 'attention' in module.__class__.__name__.lower():
                hooks.append(module.register_forward_hook(hook_fn))
                
        with torch.no_grad():
            self.model(image)
            
        for hook in hooks:
            hook.remove()
            
        return attention_maps
    
    def rollout(
        self,
        image: torch.Tensor,
        discard_ratio: float = 0.9
    ) -> np.ndarray:
        """
        Compute attention rollout.
        
        Args:
            image: Input image tensor
            discard_ratio: Ratio of lowest attention to discard
            
        Returns:
            Attention map as numpy array
        """
        attention_maps = self.get_attention_maps(image)
        
        if not attention_maps:
            raise ValueError("No attention maps found")
            
        # Initialize with identity
        result = torch.eye(attention_maps[0].shape[-1])
        
        for attention in attention_maps:
            # Fuse heads
            if self.head_fusion == 'mean':
                attention_fused = attention.mean(dim=1)
            elif self.head_fusion == 'max':
                attention_fused = attention.max(dim=1)[0]
            else:
                attention_fused = attention.min(dim=1)[0]
                
            # Add identity for residual
            attention_fused = attention_fused + torch.eye(attention_fused.shape[-1])
            attention_fused = attention_fused / attention_fused.sum(dim=-1, keepdim=True)
            
            result = torch.matmul(attention_fused, result)
            
        # Get CLS token attention
        mask = result[0, 0, 1:]  # Skip CLS token
        
        # Reshape to 2D
        size = int(np.sqrt(mask.shape[0]))
        mask = mask.reshape(size, size)
        
        return mask.numpy()


if __name__ == "__main__":
    print("Model Explainability Module")
    print("=" * 40)
    print("Available explainers:")
    print("  - GradCAMExplainer")
    print("  - GradCAMPlusPlus")
    print("  - AttentionRollout (for ViT)")
    print()
    print("Usage:")
    print("  explainer = GradCAMExplainer(model)")
    print("  cam = explainer.generate_cam(image)")
    print("  explainer.visualize(image)")
