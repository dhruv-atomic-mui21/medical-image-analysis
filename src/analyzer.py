"""
Medical Image Analyzer
Deep learning for medical imaging analysis
"""

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
from typing import Dict, List, Optional, Union
from pathlib import Path


class MedicalImageAnalyzer:
    """
    Medical image analysis system.
    
    Supports:
    - X-ray classification (pneumonia, COVID-19, normal)
    - Tumor classification
    - Anomaly detection
    """
    
    def __init__(
        self,
        task: str = 'classification',
        model_name: str = 'resnet50',
        num_classes: int = 3,
        class_names: Optional[List[str]] = None,
        weights_path: Optional[str] = None,
        device: Optional[str] = None
    ):
        """
        Initialize medical image analyzer.
        
        Args:
            task: Analysis task ('classification', 'segmentation')
            model_name: Model architecture
            num_classes: Number of classes
            class_names: Names for each class
            weights_path: Path to pretrained weights
            device: Device to use
        """
        self.task = task
        self.num_classes = num_classes
        self.class_names = class_names or [f'class_{i}' for i in range(num_classes)]
        
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        print(f"Using device: {self.device}")
        
        # Build model
        self.model = self._build_model(model_name, num_classes)
        
        if weights_path and Path(weights_path).exists():
            self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
            
        self.model.to(self.device)
        self.model.eval()
        
        # Preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
    def _build_model(self, model_name: str, num_classes: int) -> nn.Module:
        """Build classification model."""
        if model_name == 'resnet50':
            model = models.resnet50(pretrained=True)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        elif model_name == 'densenet121':
            model = models.densenet121(pretrained=True)
            model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        elif model_name == 'efficientnet':
            model = models.efficientnet_b0(pretrained=True)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        else:
            raise ValueError(f"Unknown model: {model_name}")
            
        return model
    
    def analyze(
        self,
        image: Union[str, Image.Image, np.ndarray],
        return_probs: bool = True
    ) -> Dict:
        """
        Analyze medical image.
        
        Args:
            image: Image path, PIL Image, or numpy array
            return_probs: Return all class probabilities
            
        Returns:
            Analysis results dict
        """
        # Load image
        if isinstance(image, str):
            img = Image.open(image).convert('RGB')
            img_path = image
        elif isinstance(image, np.ndarray):
            img = Image.fromarray(image).convert('RGB')
            img_path = "array_input"
        else:
            img = image.convert('RGB')
            img_path = "pil_input"
        
        # Preprocess
        img_tensor = self.transform(img).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(img_tensor)
            probs = torch.softmax(outputs, dim=1)
            
        pred_idx = probs.argmax(dim=1).item()
        confidence = probs[0, pred_idx].item()
        
        result = {
            'prediction': self.class_names[pred_idx],
            'class_id': pred_idx,
            'confidence': confidence,
            'image_path': img_path
        }
        
        if return_probs:
            result['probabilities'] = {
                name: probs[0, i].item()
                for i, name in enumerate(self.class_names)
            }
            
        return result
    
    def analyze_batch(
        self,
        images: List[Union[str, Image.Image]],
        batch_size: int = 16
    ) -> List[Dict]:
        """Analyze multiple images."""
        results = []
        
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            
            # Load and transform
            tensors = []
            for img in batch:
                if isinstance(img, str):
                    pil_img = Image.open(img).convert('RGB')
                else:
                    pil_img = img.convert('RGB')
                tensors.append(self.transform(pil_img))
                
            batch_tensor = torch.stack(tensors).to(self.device)
            
            # Predict
            with torch.no_grad():
                outputs = self.model(batch_tensor)
                probs = torch.softmax(outputs, dim=1)
                
            for j, prob in enumerate(probs):
                pred_idx = prob.argmax().item()
                results.append({
                    'prediction': self.class_names[pred_idx],
                    'confidence': prob[pred_idx].item()
                })
                
        return results
    
    def get_gradcam(
        self,
        image: Union[str, Image.Image],
        target_class: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate GradCAM heatmap for explainability.
        
        Args:
            image: Input image
            target_class: Class to explain (None for predicted class)
            
        Returns:
            Heatmap as numpy array
        """
        from torchvision.models.feature_extraction import create_feature_extractor
        
        # Load image
        if isinstance(image, str):
            img = Image.open(image).convert('RGB')
        else:
            img = image.convert('RGB')
            
        img_tensor = self.transform(img).unsqueeze(0).to(self.device)
        img_tensor.requires_grad = True
        
        # Get last conv layer output
        # This is a simplified version
        self.model.eval()
        outputs = self.model(img_tensor)
        
        if target_class is None:
            target_class = outputs.argmax(dim=1).item()
            
        # Backward
        self.model.zero_grad()
        outputs[0, target_class].backward()
        
        # Generate heatmap (simplified)
        gradients = img_tensor.grad.data
        heatmap = gradients.abs().mean(dim=1).squeeze().cpu().numpy()
        
        return heatmap
    
    def load_dicom(self, dicom_path: str) -> np.ndarray:
        """Load DICOM file."""
        try:
            import pydicom
            ds = pydicom.dcmread(dicom_path)
            pixel_array = ds.pixel_array
            
            # Normalize to 0-255
            pixel_array = ((pixel_array - pixel_array.min()) / 
                          (pixel_array.max() - pixel_array.min()) * 255).astype(np.uint8)
            
            return pixel_array
        except ImportError:
            print("Install pydicom: pip install pydicom")
            return None
    
    def save(self, path: str):
        """Save model weights."""
        torch.save(self.model.state_dict(), path)
        
    def load_weights(self, path: str):
        """Load model weights."""
        self.model.load_state_dict(torch.load(path, map_location=self.device))


if __name__ == "__main__":
    print("Medical Image Analyzer")
    print("=" * 40)
    print("Usage:")
    print("  analyzer = MedicalImageAnalyzer(")
    print("      task='classification',")
    print("      num_classes=3,")
    print("      class_names=['normal', 'pneumonia', 'covid']")
    print("  )")
    print("  result = analyzer.analyze('xray.png')")
    print()
    print("⚠️  For research purposes only. Not for clinical use.")
