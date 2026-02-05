# Notebooks

Training notebooks for medical image analysis models.

## Available Notebooks

| Notebook | Description |
|----------|-------------|
| `train_model_colab.ipynb` | Complete training pipeline for chest X-ray classification |

## Training Notebook

The `train_model_colab.ipynb` notebook provides a complete pipeline for training a pneumonia detection model on Google Colab.

### Features

- Multiple architectures: ResNet-50, DenseNet-121, EfficientNet-B0
- Transfer learning with ImageNet pretrained weights
- Medical imaging data augmentation
- Mixed precision training (AMP)
- GradCAM visualization
- Model export to PyTorch, ONNX, TorchScript

### Quick Start

1. Open `train_model_colab.ipynb` in [Google Colab](https://colab.research.google.com)
2. Select Runtime > Change runtime type > GPU (T4)
3. Upload your `kaggle.json` when prompted
4. Run all cells

### Dataset

The notebook downloads the Chest X-ray Pneumonia dataset automatically:
- Source: [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- Classes: NORMAL, PNEUMONIA
- Size: ~5,800 images

### Output

After training, the following files are saved to Google Drive:

```
/content/drive/MyDrive/medical_image_analysis/
├── models/
│   ├── best_model.pth
│   └── medical_classifier_resnet50.pth
├── visualizations/
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   └── gradcam_analysis.png
└── results/
    ├── test_metrics.json
    └── training_history.csv
```

### Configuration

Modify training parameters in the notebook:

```python
TRAIN_CONFIG = {
    'architecture': 'resnet50',   # resnet50, densenet121, efficientnet_b0
    'batch_size': 32,
    'epochs': 20,
    'lr': 1e-4,
    'use_amp': True,
}
```

### Performance

Expected results on the test set:

| Metric | Score |
|--------|-------|
| Accuracy | 95%+ |
| AUC-ROC | 98%+ |

## Research References

- He et al. (2016) - Deep Residual Learning
- Rajpurkar et al. (2017) - CheXNet
- Selvaraju et al. (2017) - Grad-CAM

## Disclaimer

For research and educational purposes only. Not for clinical use.