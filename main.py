#!/usr/bin/env python3
"""
Medical Image Analysis CLI
Command-line interface for analyzing medical images.
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))


def main():
    parser = argparse.ArgumentParser(
        description="Medical Image Analysis CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Classify an X-ray image
  python main.py classify xray.png

  # Classify with specific model
  python main.py classify xray.png --model densenet121

  # Segment a CT scan
  python main.py segment ct_scan.png --output mask.png

  # Generate GradCAM explanation
  python main.py explain xray.png --output gradcam.png

  # Start API server
  python main.py serve --port 8000
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Classify command
    classify_parser = subparsers.add_parser('classify', help='Classify medical image')
    classify_parser.add_argument('image', help='Path to image file')
    classify_parser.add_argument('--model', default='resnet50',
                                choices=['resnet50', 'densenet121', 'efficientnet_b0'],
                                help='Model architecture')
    classify_parser.add_argument('--weights', help='Path to model weights')
    classify_parser.add_argument('--classes', nargs='+',
                                default=['normal', 'pneumonia', 'covid'],
                                help='Class names')
    
    # Segment command
    segment_parser = subparsers.add_parser('segment', help='Segment medical image')
    segment_parser.add_argument('image', help='Path to image file')
    segment_parser.add_argument('--output', '-o', help='Output mask path')
    segment_parser.add_argument('--threshold', type=float, default=0.5,
                               help='Segmentation threshold')
    
    # Explain command
    explain_parser = subparsers.add_parser('explain', help='Generate GradCAM explanation')
    explain_parser.add_argument('image', help='Path to image file')
    explain_parser.add_argument('--output', '-o', help='Output visualization path')
    explain_parser.add_argument('--target-class', type=int, help='Target class index')
    
    # Serve command
    serve_parser = subparsers.add_parser('serve', help='Start API server')
    serve_parser.add_argument('--host', default='0.0.0.0', help='Host address')
    serve_parser.add_argument('--port', type=int, default=8000, help='Port number')
    serve_parser.add_argument('--reload', action='store_true', help='Enable auto-reload')
    
    # DICOM command
    dicom_parser = subparsers.add_parser('dicom', help='Process DICOM files')
    dicom_parser.add_argument('input', help='DICOM file or directory')
    dicom_parser.add_argument('--output', '-o', help='Output path')
    dicom_parser.add_argument('--preset', 
                             choices=['lung', 'mediastinum', 'bone', 'brain'],
                             help='Window preset')
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return 0
    
    if args.command == 'classify':
        return classify_image(args)
    elif args.command == 'segment':
        return segment_image(args)
    elif args.command == 'explain':
        return explain_image(args)
    elif args.command == 'serve':
        return start_server(args)
    elif args.command == 'dicom':
        return process_dicom(args)
    
    return 0


def classify_image(args):
    """Classify a medical image."""
    print(f"Classifying: {args.image}")
    print(f"Model: {args.model}")
    print("-" * 40)
    
    from src.analyzer import MedicalImageAnalyzer
    
    analyzer = MedicalImageAnalyzer(
        task='classification',
        model_name=args.model,
        num_classes=len(args.classes),
        class_names=args.classes,
        weights_path=args.weights
    )
    
    result = analyzer.analyze(args.image, return_probs=True)
    
    print(f"\nPrediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']:.2%}")
    print("\nAll probabilities:")
    for name, prob in result['probabilities'].items():
        bar = "█" * int(prob * 30)
        print(f"  {name:15} {prob:.4f} {bar}")
    
    return 0


def segment_image(args):
    """Segment a medical image."""
    print(f"Segmenting: {args.image}")
    print("-" * 40)
    
    import torch
    from PIL import Image
    from torchvision import transforms
    from src.segmentation import UNetSegmenter
    import numpy as np
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Load model
    model = UNetSegmenter(in_channels=3, out_channels=1).to(device)
    model.eval()
    
    # Load and preprocess image
    image = Image.open(args.image).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor()
    ])
    
    img_tensor = transform(image).unsqueeze(0).to(device)
    
    # Segment
    with torch.no_grad():
        output = model(img_tensor)
        mask = (torch.sigmoid(output) > args.threshold).float()
    
    # Save mask
    mask_np = mask.squeeze().cpu().numpy()
    mask_img = Image.fromarray((mask_np * 255).astype(np.uint8))
    
    output_path = args.output or args.image.replace('.', '_mask.')
    mask_img.save(output_path)
    
    print(f"Mask saved to: {output_path}")
    
    return 0


def explain_image(args):
    """Generate GradCAM explanation."""
    print(f"Explaining: {args.image}")
    print("-" * 40)
    
    from PIL import Image
    from src.analyzer import MedicalImageAnalyzer
    from src.explainability import GradCAMExplainer
    
    # Load analyzer
    analyzer = MedicalImageAnalyzer(
        task='classification',
        num_classes=3,
        class_names=['normal', 'pneumonia', 'covid']
    )
    
    # Create explainer
    explainer = GradCAMExplainer(analyzer.model)
    
    # Load image
    image = Image.open(args.image).convert('RGB')
    
    # Generate explanation
    output_path = args.output or args.image.replace('.', '_gradcam.')
    explainer.visualize(
        image,
        target_class=args.target_class,
        save_path=output_path,
        show=False
    )
    
    print(f"GradCAM saved to: {output_path}")
    
    return 0


def start_server(args):
    """Start the API server."""
    print(f"Starting server at http://{args.host}:{args.port}")
    print("-" * 40)
    
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload
    )
    
    return 0


def process_dicom(args):
    """Process DICOM files."""
    print(f"Processing: {args.input}")
    print("-" * 40)
    
    from src.dicom_utils import DicomLoader
    
    loader = DicomLoader()
    input_path = Path(args.input)
    
    if input_path.is_file():
        # Single file
        image, metadata = loader.load(str(input_path))
        
        print(f"Patient ID: {metadata.get('patient_id', 'N/A')}")
        print(f"Modality: {metadata.get('modality', 'N/A')}")
        print(f"Size: {metadata.get('rows', 0)}x{metadata.get('columns', 0)}")
        
        if args.output:
            loader.save_as_png(image, args.output, preset=args.preset)
            print(f"Saved to: {args.output}")
            
    elif input_path.is_dir():
        # Series
        volume, metadata_list = loader.load_series(str(input_path))
        print(f"Loaded {len(metadata_list)} slices")
        print(f"Volume shape: {volume.shape}")
    else:
        print(f"Error: {args.input} not found")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
