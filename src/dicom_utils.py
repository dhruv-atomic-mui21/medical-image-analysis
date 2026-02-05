"""
DICOM Utilities Module
Functions for loading, processing, and converting DICOM medical images.
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from PIL import Image
import warnings


class DicomLoader:
    """
    DICOM file loader and processor.
    
    Handles:
    - Loading DICOM files
    - Window/level adjustments
    - Metadata extraction
    - Conversion to standard formats
    """
    
    # Common window presets for different modalities
    WINDOW_PRESETS = {
        'lung': {'center': -600, 'width': 1500},
        'mediastinum': {'center': 40, 'width': 400},
        'bone': {'center': 300, 'width': 1500},
        'brain': {'center': 40, 'width': 80},
        'subdural': {'center': 75, 'width': 215},
        'stroke': {'center': 40, 'width': 40},
        'liver': {'center': 60, 'width': 150},
        'soft_tissue': {'center': 50, 'width': 350},
    }
    
    def __init__(self):
        """Initialize DICOM loader."""
        self._check_pydicom()
        
    def _check_pydicom(self):
        """Check if pydicom is available."""
        try:
            import pydicom
            self.pydicom = pydicom
        except ImportError:
            raise ImportError(
                "pydicom is required. Install with: pip install pydicom"
            )
    
    def load(
        self,
        path: Union[str, Path],
        apply_modality_lut: bool = True,
        apply_voi_lut: bool = True
    ) -> Tuple[np.ndarray, Dict]:
        """
        Load a DICOM file.
        
        Args:
            path: Path to DICOM file
            apply_modality_lut: Apply rescale slope/intercept
            apply_voi_lut: Apply VOI LUT if present
            
        Returns:
            Tuple of (pixel_array, metadata_dict)
        """
        ds = self.pydicom.dcmread(str(path))
        
        # Get pixel data
        pixel_array = ds.pixel_array.astype(np.float32)
        
        # Apply modality LUT (rescale)
        if apply_modality_lut:
            slope = getattr(ds, 'RescaleSlope', 1)
            intercept = getattr(ds, 'RescaleIntercept', 0)
            pixel_array = pixel_array * slope + intercept
            
        # Apply VOI LUT if present
        if apply_voi_lut and hasattr(ds, 'WindowCenter'):
            center = ds.WindowCenter
            width = ds.WindowWidth
            if isinstance(center, list):
                center = center[0]
            if isinstance(width, list):
                width = width[0]
            pixel_array = apply_window_level(pixel_array, center, width)
            
        # Extract metadata
        metadata = self._extract_metadata(ds)
        
        return pixel_array, metadata
    
    def _extract_metadata(self, ds) -> Dict:
        """Extract relevant metadata from DICOM dataset."""
        metadata = {}
        
        # Patient info
        metadata['patient_id'] = str(getattr(ds, 'PatientID', ''))
        metadata['patient_name'] = str(getattr(ds, 'PatientName', ''))
        metadata['patient_age'] = str(getattr(ds, 'PatientAge', ''))
        metadata['patient_sex'] = str(getattr(ds, 'PatientSex', ''))
        
        # Study info
        metadata['study_date'] = str(getattr(ds, 'StudyDate', ''))
        metadata['study_description'] = str(getattr(ds, 'StudyDescription', ''))
        metadata['study_id'] = str(getattr(ds, 'StudyID', ''))
        
        # Series info
        metadata['series_description'] = str(getattr(ds, 'SeriesDescription', ''))
        metadata['series_number'] = int(getattr(ds, 'SeriesNumber', 0))
        metadata['modality'] = str(getattr(ds, 'Modality', ''))
        
        # Image info
        metadata['rows'] = int(getattr(ds, 'Rows', 0))
        metadata['columns'] = int(getattr(ds, 'Columns', 0))
        metadata['bits_allocated'] = int(getattr(ds, 'BitsAllocated', 0))
        metadata['bits_stored'] = int(getattr(ds, 'BitsStored', 0))
        
        # Pixel spacing
        if hasattr(ds, 'PixelSpacing'):
            metadata['pixel_spacing'] = [float(x) for x in ds.PixelSpacing]
        else:
            metadata['pixel_spacing'] = None
            
        # Slice info
        metadata['slice_thickness'] = float(getattr(ds, 'SliceThickness', 0))
        metadata['slice_location'] = float(getattr(ds, 'SliceLocation', 0))
        
        # Window/level
        if hasattr(ds, 'WindowCenter'):
            center = ds.WindowCenter
            width = ds.WindowWidth
            metadata['window_center'] = center[0] if isinstance(center, list) else center
            metadata['window_width'] = width[0] if isinstance(width, list) else width
            
        return metadata
    
    def load_series(
        self,
        directory: Union[str, Path],
        sort_by_position: bool = True
    ) -> Tuple[np.ndarray, List[Dict]]:
        """
        Load a series of DICOM files from a directory.
        
        Args:
            directory: Directory containing DICOM files
            sort_by_position: Sort by slice position
            
        Returns:
            Tuple of (3D_volume, list_of_metadata)
        """
        directory = Path(directory)
        
        # Find DICOM files
        dicom_files = []
        for ext in ['*.dcm', '*.DCM', '*']:
            dicom_files.extend(directory.glob(ext))
            
        # Filter to valid DICOM
        valid_files = []
        for f in dicom_files:
            try:
                ds = self.pydicom.dcmread(str(f), stop_before_pixels=True)
                if hasattr(ds, 'PixelData') or hasattr(ds, 'pixel_array'):
                    valid_files.append(f)
            except:
                continue
                
        if not valid_files:
            raise ValueError(f"No valid DICOM files found in {directory}")
            
        # Load all slices
        slices = []
        for f in valid_files:
            pixel_array, metadata = self.load(f)
            metadata['file_path'] = str(f)
            slices.append((pixel_array, metadata))
            
        # Sort by slice location or instance number
        if sort_by_position:
            slices.sort(key=lambda x: (
                x[1].get('slice_location', 0),
                x[1].get('series_number', 0)
            ))
            
        # Stack into 3D volume
        volume = np.stack([s[0] for s in slices], axis=0)
        metadata_list = [s[1] for s in slices]
        
        return volume, metadata_list
    
    def to_image(
        self,
        pixel_array: np.ndarray,
        window_center: Optional[float] = None,
        window_width: Optional[float] = None,
        preset: Optional[str] = None
    ) -> Image.Image:
        """
        Convert DICOM pixel array to PIL Image.
        
        Args:
            pixel_array: DICOM pixel data
            window_center: Window center for contrast
            window_width: Window width for contrast
            preset: Window preset name (e.g., 'lung', 'brain')
            
        Returns:
            PIL Image
        """
        if preset and preset in self.WINDOW_PRESETS:
            window_center = self.WINDOW_PRESETS[preset]['center']
            window_width = self.WINDOW_PRESETS[preset]['width']
            
        if window_center is not None and window_width is not None:
            pixel_array = apply_window_level(pixel_array, window_center, window_width)
            
        # Normalize to 0-255
        pixel_array = ((pixel_array - pixel_array.min()) / 
                      (pixel_array.max() - pixel_array.min() + 1e-8) * 255)
        pixel_array = pixel_array.astype(np.uint8)
        
        return Image.fromarray(pixel_array)
    
    def save_as_png(
        self,
        pixel_array: np.ndarray,
        output_path: Union[str, Path],
        window_center: Optional[float] = None,
        window_width: Optional[float] = None,
        preset: Optional[str] = None
    ):
        """Save DICOM as PNG image."""
        image = self.to_image(pixel_array, window_center, window_width, preset)
        image.save(str(output_path))


def apply_window_level(
    image: np.ndarray,
    window_center: float,
    window_width: float
) -> np.ndarray:
    """
    Apply window/level (contrast) adjustment.
    
    This is the standard DICOM windowing formula:
    - Values below (center - width/2) become 0
    - Values above (center + width/2) become 255
    - Values in between are linearly scaled
    
    Args:
        image: Input image array
        window_center: Center of the window
        window_width: Width of the window
        
    Returns:
        Windowed image array
    """
    min_value = window_center - window_width / 2
    max_value = window_center + window_width / 2
    
    windowed = np.clip(image, min_value, max_value)
    windowed = ((windowed - min_value) / (max_value - min_value) * 255)
    
    return windowed.astype(np.uint8)


def normalize_hu(image: np.ndarray) -> np.ndarray:
    """
    Normalize Hounsfield units to 0-1 range.
    
    Standard HU range: -1000 (air) to +1000 (bone)
    """
    MIN_HU = -1000
    MAX_HU = 1000
    
    image = np.clip(image, MIN_HU, MAX_HU)
    image = (image - MIN_HU) / (MAX_HU - MIN_HU)
    
    return image


def extract_lung_mask(
    ct_volume: np.ndarray,
    threshold: float = -400
) -> np.ndarray:
    """
    Extract lung region mask from CT volume.
    
    Args:
        ct_volume: CT volume in Hounsfield units
        threshold: HU threshold for lung tissue
        
    Returns:
        Binary mask of lung regions
    """
    try:
        from scipy import ndimage
        from skimage import morphology
    except ImportError:
        raise ImportError("scipy and scikit-image required for lung segmentation")
    
    # Threshold
    binary = ct_volume < threshold
    
    # Clear border
    cleared = morphology.clear_border(binary)
    
    # Label connected components
    labeled, num_features = ndimage.label(cleared)
    
    # Find largest components (should be lungs)
    if num_features > 0:
        sizes = ndimage.sum(cleared, labeled, range(1, num_features + 1))
        top_labels = np.argsort(sizes)[-2:] + 1  # Top 2 largest
        
        mask = np.isin(labeled, top_labels)
        
        # Fill holes
        mask = ndimage.binary_fill_holes(mask)
        
        return mask.astype(np.uint8)
    
    return np.zeros_like(ct_volume, dtype=np.uint8)


if __name__ == "__main__":
    print("DICOM Utilities Module")
    print("=" * 40)
    print()
    print("Available presets:")
    for name, values in DicomLoader.WINDOW_PRESETS.items():
        print(f"  {name}: center={values['center']}, width={values['width']}")
    print()
    print("Usage:")
    print("  loader = DicomLoader()")
    print("  image, metadata = loader.load('scan.dcm')")
    print("  pil_image = loader.to_image(image, preset='lung')")
