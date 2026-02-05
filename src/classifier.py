"""
X-Ray Classification Module
Supports multiple architectures for chest X-ray classification.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Callable
from tqdm import tqdm


class XRayDataset(Dataset):
    """Dataset for chest X-ray images."""
    
    def __init__(
        self,
        image_paths: List[str],
        labels: List[int],
        transform: Optional[Callable] = None
    ):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        image = Image.open(self.image_paths[idx]).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
            
        return image, label


class XRayClassifier(nn.Module):
    """
    Chest X-ray classifier using transfer learning.
    
    Supports:
    - ResNet50, ResNet101
    - DenseNet121, DenseNet169
    - EfficientNet-B0, B1, B2
    """
    
    ARCHITECTURES = {
        'resnet50': (models.resnet50, 'fc', 2048),
        'resnet101': (models.resnet101, 'fc', 2048),
        'densenet121': (models.densenet121, 'classifier', 1024),
        'densenet169': (models.densenet169, 'classifier', 1664),
        'efficientnet_b0': (models.efficientnet_b0, 'classifier', 1280),
        'efficientnet_b1': (models.efficientnet_b1, 'classifier', 1280),
    }
    
    def __init__(
        self,
        num_classes: int = 2,
        architecture: str = 'resnet50',
        pretrained: bool = True,
        dropout: float = 0.5
    ):
        super().__init__()
        
        if architecture not in self.ARCHITECTURES:
            raise ValueError(f"Unknown architecture: {architecture}. "
                           f"Choose from {list(self.ARCHITECTURES.keys())}")
        
        model_fn, classifier_name, in_features = self.ARCHITECTURES[architecture]
        
        # Load base model
        weights = 'IMAGENET1K_V1' if pretrained else None
        self.backbone = model_fn(weights=weights)
        
        # Replace classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(512, num_classes)
        )
        
        # Replace the classifier layer
        if 'resnet' in architecture:
            self.backbone.fc = self.classifier
        elif 'densenet' in architecture:
            self.backbone.classifier = self.classifier
        elif 'efficientnet' in architecture:
            self.backbone.classifier = self.classifier
            
        self.num_classes = num_classes
        self.architecture = architecture
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features before the classifier."""
        if 'resnet' in self.architecture:
            x = self.backbone.conv1(x)
            x = self.backbone.bn1(x)
            x = self.backbone.relu(x)
            x = self.backbone.maxpool(x)
            x = self.backbone.layer1(x)
            x = self.backbone.layer2(x)
            x = self.backbone.layer3(x)
            x = self.backbone.layer4(x)
            x = self.backbone.avgpool(x)
            x = torch.flatten(x, 1)
        return x
    
    def freeze_backbone(self):
        """Freeze backbone weights for fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        # Unfreeze classifier
        for param in self.classifier.parameters():
            param.requires_grad = True
            
    def unfreeze_backbone(self):
        """Unfreeze all weights."""
        for param in self.backbone.parameters():
            param.requires_grad = True


class ClassifierTrainer:
    """Training manager for X-ray classifier."""
    
    def __init__(
        self,
        model: XRayClassifier,
        device: str = 'cuda',
        class_weights: Optional[torch.Tensor] = None
    ):
        self.model = model.to(device)
        self.device = device
        
        if class_weights is not None:
            self.criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        else:
            self.criterion = nn.CrossEntropyLoss()
            
    def train_epoch(
        self,
        train_loader: DataLoader,
        optimizer: optim.Optimizer,
        scheduler: Optional[optim.lr_scheduler._LRScheduler] = None
    ) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc="Training")
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'acc': f"{100.*correct/total:.2f}%"
            })
            
        if scheduler:
            scheduler.step()
            
        return {
            'loss': total_loss / len(train_loader),
            'accuracy': correct / total
        }
    
    @torch.no_grad()
    def evaluate(self, val_loader: DataLoader) -> Dict[str, float]:
        """Evaluate the model."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        
        for images, labels in tqdm(val_loader, desc="Evaluating"):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
        return {
            'loss': total_loss / len(val_loader),
            'accuracy': correct / total,
            'predictions': np.array(all_preds),
            'labels': np.array(all_labels)
        }
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 20,
        lr: float = 1e-4,
        weight_decay: float = 1e-5,
        early_stopping: int = 5,
        save_path: Optional[str] = None
    ) -> Dict[str, List[float]]:
        """Full training loop with validation."""
        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
        
        history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': []
        }
        best_val_acc = 0.0
        patience_counter = 0
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            print("-" * 40)
            
            # Train
            train_metrics = self.train_epoch(train_loader, optimizer, scheduler)
            history['train_loss'].append(train_metrics['loss'])
            history['train_acc'].append(train_metrics['accuracy'])
            
            # Validate
            val_metrics = self.evaluate(val_loader)
            history['val_loss'].append(val_metrics['loss'])
            history['val_acc'].append(val_metrics['accuracy'])
            
            print(f"Train Loss: {train_metrics['loss']:.4f}, "
                  f"Train Acc: {train_metrics['accuracy']:.4f}")
            print(f"Val Loss: {val_metrics['loss']:.4f}, "
                  f"Val Acc: {val_metrics['accuracy']:.4f}")
            
            # Save best model
            if val_metrics['accuracy'] > best_val_acc:
                best_val_acc = val_metrics['accuracy']
                patience_counter = 0
                if save_path:
                    torch.save(self.model.state_dict(), save_path)
                    print(f"Saved best model with val_acc: {best_val_acc:.4f}")
            else:
                patience_counter += 1
                
            # Early stopping
            if patience_counter >= early_stopping:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break
                
        return history


def create_classifier(
    num_classes: int = 2,
    architecture: str = 'resnet50',
    weights_path: Optional[str] = None,
    device: str = 'cuda'
) -> XRayClassifier:
    """
    Factory function to create a classifier.
    
    Args:
        num_classes: Number of output classes
        architecture: Model architecture
        weights_path: Path to pretrained weights
        device: Device to use
        
    Returns:
        Initialized classifier
    """
    model = XRayClassifier(
        num_classes=num_classes,
        architecture=architecture,
        pretrained=weights_path is None
    )
    
    if weights_path and Path(weights_path).exists():
        model.load_state_dict(torch.load(weights_path, map_location=device))
        
    return model.to(device)


def get_augmentation_transforms(train: bool = True) -> transforms.Compose:
    """Get data augmentation transforms."""
    if train:
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])


if __name__ == "__main__":
    print("X-Ray Classifier Module")
    print("=" * 40)
    
    # Example: Create a classifier
    model = XRayClassifier(num_classes=3, architecture='resnet50')
    print(f"Model: {model.architecture}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test forward pass
    x = torch.randn(1, 3, 224, 224)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
