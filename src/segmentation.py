"""
Medical Image Segmentation Module
U-Net and related architectures for medical image segmentation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import numpy as np
from typing import Dict, List, Optional, Tuple


class ConvBlock(nn.Module):
    """Double convolution block for U-Net."""
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNetEncoder(nn.Module):
    """U-Net encoder (contracting path)."""
    
    def __init__(self, in_channels: int = 3, features: List[int] = [64, 128, 256, 512]):
        super().__init__()
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        
        for feature in features:
            self.encoders.append(ConvBlock(in_channels, feature))
            self.pools.append(nn.MaxPool2d(2, 2))
            in_channels = feature
            
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        skip_connections = []
        
        for encoder, pool in zip(self.encoders, self.pools):
            x = encoder(x)
            skip_connections.append(x)
            x = pool(x)
            
        return x, skip_connections


class UNetDecoder(nn.Module):
    """U-Net decoder (expanding path)."""
    
    def __init__(self, features: List[int] = [512, 256, 128, 64]):
        super().__init__()
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        
        for i in range(len(features) - 1):
            self.upconvs.append(
                nn.ConvTranspose2d(features[i], features[i+1], 2, stride=2)
            )
            self.decoders.append(
                ConvBlock(features[i], features[i+1])
            )
            
    def forward(
        self,
        x: torch.Tensor,
        skip_connections: List[torch.Tensor]
    ) -> torch.Tensor:
        skip_connections = skip_connections[::-1]  # Reverse order
        
        for i, (upconv, decoder) in enumerate(zip(self.upconvs, self.decoders)):
            x = upconv(x)
            
            # Handle size mismatch
            skip = skip_connections[i]
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:])
                
            x = torch.cat([skip, x], dim=1)
            x = decoder(x)
            
        return x


class UNetSegmenter(nn.Module):
    """
    U-Net architecture for medical image segmentation.
    
    Features:
    - Encoder-decoder with skip connections
    - Configurable depth and features
    - Optional pretrained encoder
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        features: List[int] = [64, 128, 256, 512],
        pretrained_encoder: bool = False
    ):
        super().__init__()
        
        self.encoder = UNetEncoder(in_channels, features)
        
        # Bottleneck
        self.bottleneck = ConvBlock(features[-1], features[-1] * 2)
        
        # Decoder
        decoder_features = [features[-1] * 2] + features[::-1]
        self.decoder = UNetDecoder(decoder_features)
        
        # Final convolution
        self.final_conv = nn.Conv2d(features[0], out_channels, 1)
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        x, skip_connections = self.encoder(x)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        # Decoder
        x = self.decoder(x, skip_connections)
        
        # Final
        x = self.final_conv(x)
        
        return x
    
    def predict(
        self,
        x: torch.Tensor,
        threshold: float = 0.5
    ) -> torch.Tensor:
        """Generate binary segmentation mask."""
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.sigmoid(logits)
            mask = (probs > threshold).float()
        return mask


class ResNetUNet(nn.Module):
    """U-Net with ResNet encoder (pretrained)."""
    
    def __init__(
        self,
        out_channels: int = 1,
        encoder_name: str = 'resnet34',
        pretrained: bool = True
    ):
        super().__init__()
        
        # Load pretrained ResNet
        if encoder_name == 'resnet34':
            resnet = models.resnet34(weights='IMAGENET1K_V1' if pretrained else None)
            encoder_channels = [64, 64, 128, 256, 512]
        elif encoder_name == 'resnet50':
            resnet = models.resnet50(weights='IMAGENET1K_V1' if pretrained else None)
            encoder_channels = [64, 256, 512, 1024, 2048]
        else:
            raise ValueError(f"Unknown encoder: {encoder_name}")
            
        # Encoder layers
        self.encoder0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.pool0 = resnet.maxpool
        self.encoder1 = resnet.layer1
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4
        
        # Decoder
        self.upconv4 = nn.ConvTranspose2d(encoder_channels[4], encoder_channels[3], 2, 2)
        self.decoder4 = ConvBlock(encoder_channels[4], encoder_channels[3])
        
        self.upconv3 = nn.ConvTranspose2d(encoder_channels[3], encoder_channels[2], 2, 2)
        self.decoder3 = ConvBlock(encoder_channels[3], encoder_channels[2])
        
        self.upconv2 = nn.ConvTranspose2d(encoder_channels[2], encoder_channels[1], 2, 2)
        self.decoder2 = ConvBlock(encoder_channels[2], encoder_channels[1])
        
        self.upconv1 = nn.ConvTranspose2d(encoder_channels[1], encoder_channels[0], 2, 2)
        self.decoder1 = ConvBlock(encoder_channels[1], encoder_channels[0])
        
        self.upconv0 = nn.ConvTranspose2d(encoder_channels[0], 32, 2, 2)
        self.decoder0 = ConvBlock(32 + 3, 32)  # +3 for original image
        
        self.final = nn.Conv2d(32, out_channels, 1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Store input for skip connection
        input_img = x
        
        # Encoder
        e0 = self.encoder0(x)
        p0 = self.pool0(e0)
        e1 = self.encoder1(p0)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)
        
        # Decoder with skip connections
        d4 = self.upconv4(e4)
        d4 = torch.cat([d4, e3], dim=1)
        d4 = self.decoder4(d4)
        
        d3 = self.upconv3(d4)
        d3 = torch.cat([d3, e2], dim=1)
        d3 = self.decoder3(d3)
        
        d2 = self.upconv2(d3)
        d2 = torch.cat([d2, e1], dim=1)
        d2 = self.decoder2(d2)
        
        d1 = self.upconv1(d2)
        d1 = torch.cat([d1, e0], dim=1)
        d1 = self.decoder1(d1)
        
        d0 = self.upconv0(d1)
        d0 = F.interpolate(d0, size=input_img.shape[2:])
        d0 = torch.cat([d0, input_img], dim=1)
        d0 = self.decoder0(d0)
        
        return self.final(d0)


class DiceLoss(nn.Module):
    """Dice loss for segmentation."""
    
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth
        
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        predictions = torch.sigmoid(predictions)
        predictions = predictions.view(-1)
        targets = targets.view(-1)
        
        intersection = (predictions * targets).sum()
        dice = (2. * intersection + self.smooth) / (
            predictions.sum() + targets.sum() + self.smooth
        )
        
        return 1 - dice


class CombinedLoss(nn.Module):
    """Combined BCE + Dice loss."""
    
    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        bce_loss = self.bce(predictions, targets)
        dice_loss = self.dice(predictions, targets)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


def calculate_iou(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5
) -> float:
    """Calculate IoU (Intersection over Union)."""
    predictions = (torch.sigmoid(predictions) > threshold).float()
    
    intersection = (predictions * targets).sum()
    union = predictions.sum() + targets.sum() - intersection
    
    iou = (intersection + 1e-6) / (union + 1e-6)
    return iou.item()


if __name__ == "__main__":
    print("Medical Image Segmentation Module")
    print("=" * 40)
    
    # Test U-Net
    model = UNetSegmenter(in_channels=3, out_channels=1)
    x = torch.randn(1, 3, 256, 256)
    out = model(x)
    print(f"U-Net:")
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {out.shape}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test ResNet-UNet
    model_resnet = ResNetUNet(out_channels=1, encoder_name='resnet34')
    out_resnet = model_resnet(x)
    print(f"\nResNet-UNet:")
    print(f"  Output shape: {out_resnet.shape}")
    print(f"  Parameters: {sum(p.numel() for p in model_resnet.parameters()):,}")
