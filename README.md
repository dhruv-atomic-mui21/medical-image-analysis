# Medical Image Analysis

Deep learning framework for medical imaging: classification, segmentation, and anomaly detection.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-1.12+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Overview

A complete deep learning pipeline for medical image analysis featuring:

- **Classification**: Chest X-ray classification (Normal, Pneumonia)
- **Segmentation**: U-Net based region segmentation
- **Explainability**: GradCAM visualization for model interpretability
- **DICOM Support**: Loading and preprocessing medical imaging formats

## Results

Trained model performance on the test set:

| Metric | Score |
|--------|-------|
| Accuracy | 95.35% |
| Precision | 95.36% |
| Recall | 95.35% |
| F1-Score | 95.35% |
| AUC-ROC | 98.56% |

### Training Curves

<p align="center">
  <img src="assets/imgs/visualizations/training_curves.png" alt="Training Curves" width="600"/>
</p>

### GradCAM Visualization

<p align="center">
  <img src="assets/imgs/visualizations/gradcam_analysis.png" alt="GradCAM Visualization" width="700"/>
</p>

### Confusion Matrix

<p align="center">
  <img src="assets/imgs/visualizations/confusion_matrix.png" alt="Confusion Matrix" width="400"/>
</p>

## Installation

```bash
git clone https://github.com/yourusername/medical-image-analysis.git
cd medical-image-analysis
pip install -r requirements.txt
```

## Quick Start

### Python API

```python
from src.analyzer import MedicalImageAnalyzer

analyzer = MedicalImageAnalyzer(
    task='classification',
    num_classes=2,
    class_names=['NORMAL', 'PNEUMONIA']
)

result = analyzer.analyze('xray.png')
print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2%}")
```

### Command Line

```bash
# Classify an image
python main.py classify xray.png

# Run segmentation
python main.py segment ct_scan.png --output mask.png

# Generate GradCAM explanation
python main.py explain xray.png --output gradcam.png

# Start API server
python main.py serve --port 8000
```

### REST API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000

curl -X POST "http://localhost:8000/analyze" -F "file=@xray.png"
```

## Project Structure

```
medical-image-analysis/
├── api/
│   ├── __init__.py
│   └── main.py                   # FastAPI endpoints
├── assets/
│   └── imgs/
│       └── visualizations/
│           ├── confusion_matrix.png
│           ├── gradcam_analysis.png
│           ├── roc_curve.png
│           ├── sample_images.png
│           └── training_curves.png
├── data/
│   └── README.md                 # Dataset instructions
├── models/
│   ├── best_model.pth            # Trained model checkpoint
│   ├── medical_classifier_resnet50.pth
│   ├── MODEL_CARD.md
│   └── README.md
├── notebooks/
│   ├── README.md
│   └── train_model_colab.ipynb   # Training notebook
├── results/
│   ├── test_metrics.json
│   └── training_history.csv
├── src/
│   ├── __init__.py
│   ├── analyzer.py               # Main analyzer class
│   ├── classifier.py             # Classification models
│   ├── segmentation.py           # U-Net segmentation
│   ├── explainability.py         # GradCAM visualization
│   └── dicom_utils.py            # DICOM file handling
├── .gitignore
├── CONTRIBUTING.md
├── LICENSE
├── main.py                       # CLI entry point
├── README.md
└── requirements.txt
```

## Supported Tasks

| Task | Models | Use Case |
|------|--------|----------|
| Classification | ResNet50, DenseNet121, EfficientNet | Disease detection |
| Segmentation | U-Net, ResNet-UNet | Region localization |
| Explainability | GradCAM, GradCAM++ | Model interpretation |

## Training Your Own Model

1. Open `notebooks/train_model_colab.ipynb` in [Google Colab](https://colab.research.google.com)
2. Select Runtime > Change runtime type > GPU
3. Run all cells
4. Download trained weights to `models/`

See `notebooks/README.md` for detailed instructions.

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/analyze` | POST | Classify image |
| `/segment` | POST | Segment image |
| `/explain` | POST | Generate GradCAM |

## Dependencies

- Python 3.8+
- PyTorch 1.12+
- torchvision
- FastAPI
- pydicom
- albumentations

See `requirements.txt` for complete list.

## Disclaimer

This project is for **research and educational purposes only**. Not approved for clinical use or medical diagnosis.

## License

MIT License - see [LICENSE](LICENSE) for details.

## Citation

```bibtex
@software{medical_image_analysis,
  title = {Medical Image Analysis},
  author = {Your Name},
  year = {2026},
  url = {https://github.com/yourusername/medical-image-analysis}
}
```
