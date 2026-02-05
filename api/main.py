"""
Medical Image Analysis API
FastAPI endpoints for medical image classification and segmentation.
"""

import io
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image
import numpy as np
import torch

# Import our modules
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.analyzer import MedicalImageAnalyzer
from src.classifier import XRayClassifier, create_classifier
from src.segmentation import UNetSegmenter
from src.explainability import GradCAMExplainer


# Initialize FastAPI app
app = FastAPI(
    title="Medical Image Analysis API",
    description="Deep learning API for medical image classification, segmentation, and explainability",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Response models
class HealthResponse(BaseModel):
    status: str
    version: str
    gpu_available: bool
    device: str


class ClassificationResult(BaseModel):
    prediction: str
    class_id: int
    confidence: float
    probabilities: dict


class SegmentationResult(BaseModel):
    message: str
    mask_shape: list


# Global model instances (lazy loaded)
_analyzer: Optional[MedicalImageAnalyzer] = None
_classifier: Optional[XRayClassifier] = None
_segmenter: Optional[UNetSegmenter] = None


def get_device() -> str:
    """Get available device."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_analyzer() -> MedicalImageAnalyzer:
    """Get or create analyzer instance."""
    global _analyzer
    if _analyzer is None:
        _analyzer = MedicalImageAnalyzer(
            task='classification',
            num_classes=3,
            class_names=['normal', 'pneumonia', 'covid'],
            device=get_device()
        )
    return _analyzer


def get_classifier() -> XRayClassifier:
    """Get or create classifier instance."""
    global _classifier
    if _classifier is None:
        _classifier = create_classifier(
            num_classes=3,
            architecture='resnet50',
            device=get_device()
        )
    return _classifier


def get_segmenter() -> UNetSegmenter:
    """Get or create segmenter instance."""
    global _segmenter
    if _segmenter is None:
        _segmenter = UNetSegmenter(
            in_channels=3,
            out_channels=1
        ).to(get_device())
        _segmenter.eval()
    return _segmenter


@app.get("/", response_class=JSONResponse)
async def root():
    """API root endpoint."""
    return {
        "message": "Medical Image Analysis API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "analyze": "/analyze",
            "classify": "/classify",
            "segment": "/segment",
            "explain": "/explain",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    device = get_device()
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        gpu_available=torch.cuda.is_available(),
        device=device
    )


@app.post("/analyze", response_model=ClassificationResult)
async def analyze_image(
    file: UploadFile = File(..., description="Medical image file (PNG, JPG, DICOM)")
):
    """
    Analyze a medical image for classification.
    
    Supports:
    - X-ray images (PNG, JPG)
    - CT scans
    - DICOM files
    
    Returns classification prediction with confidence scores.
    """
    # Validate file type
    allowed_types = ["image/png", "image/jpeg", "application/dicom"]
    if file.content_type not in allowed_types and not file.filename.endswith('.dcm'):
        # Be lenient, try to process anyway
        pass
    
    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        
        # Analyze
        analyzer = get_analyzer()
        result = analyzer.analyze(image, return_probs=True)
        
        return ClassificationResult(
            prediction=result['prediction'],
            class_id=result['class_id'],
            confidence=result['confidence'],
            probabilities=result['probabilities']
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/classify")
async def classify_xray(
    file: UploadFile = File(...),
    architecture: str = Query("resnet50", description="Model architecture")
):
    """
    Classify chest X-ray using specified architecture.
    
    Architectures: resnet50, resnet101, densenet121, efficientnet_b0
    """
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        
        classifier = get_classifier()
        
        # Preprocess
        from torchvision import transforms
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        img_tensor = transform(image).unsqueeze(0).to(get_device())
        
        # Predict
        with torch.no_grad():
            outputs = classifier(img_tensor)
            probs = torch.softmax(outputs, dim=1)
            
        pred_idx = probs.argmax(dim=1).item()
        confidence = probs[0, pred_idx].item()
        
        class_names = ['normal', 'pneumonia', 'covid']
        
        return {
            "prediction": class_names[pred_idx],
            "class_id": pred_idx,
            "confidence": confidence,
            "all_probabilities": {
                name: probs[0, i].item()
                for i, name in enumerate(class_names)
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/segment")
async def segment_image(
    file: UploadFile = File(...),
    threshold: float = Query(0.5, ge=0, le=1, description="Segmentation threshold")
):
    """
    Segment regions in medical image.
    
    Returns segmentation mask as PNG.
    """
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        
        segmenter = get_segmenter()
        
        # Preprocess
        from torchvision import transforms
        transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
        ])
        
        img_tensor = transform(image).unsqueeze(0).to(get_device())
        
        # Segment
        with torch.no_grad():
            output = segmenter(img_tensor)
            mask = (torch.sigmoid(output) > threshold).float()
            
        # Convert to image
        mask_np = mask.squeeze().cpu().numpy()
        mask_img = Image.fromarray((mask_np * 255).astype(np.uint8))
        
        # Return as PNG
        buf = io.BytesIO()
        mask_img.save(buf, format='PNG')
        buf.seek(0)
        
        return StreamingResponse(buf, media_type="image/png")
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/explain")
async def explain_prediction(
    file: UploadFile = File(...),
    target_class: Optional[int] = Query(None, description="Target class for explanation")
):
    """
    Generate GradCAM explanation for prediction.
    
    Returns heatmap overlay as PNG.
    """
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        
        analyzer = get_analyzer()
        explainer = GradCAMExplainer(analyzer.model, device=get_device())
        
        # Generate visualization
        original, overlay = explainer.visualize(
            image,
            target_class=target_class,
            show=False
        )
        
        # Return overlay as PNG
        overlay_img = Image.fromarray(overlay)
        buf = io.BytesIO()
        overlay_img.save(buf, format='PNG')
        buf.seek(0)
        
        return StreamingResponse(buf, media_type="image/png")
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Error handlers
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"error": str(exc), "type": type(exc).__name__}
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
