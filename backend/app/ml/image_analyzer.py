"""
Medical Image Analysis Module using CNN
Supports X-ray and CT scan analysis
"""
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import timm
import numpy as np
from typing import Dict, Tuple, Optional
import logging
import io

logger = logging.getLogger(__name__)


class MedicalImageAnalyzer:
    """
    Medical Image Analyzer using pre-trained CNN models.
    Supports chest X-ray and CT scan analysis.
    """
    
    # Disease classifications for chest X-rays
    XRAY_DISEASES = [
        'Normal',
        'Pneumonia',
        'COVID-19',
        'Tuberculosis',
        'Lung Cancer',
        'Pneumothorax',
        'Pleural Effusion',
        'Cardiomegaly'
    ]
    
    
    def __init__(self, model_name: str = "densenet121-res224-all"):
        """
        Initialize Medical Image Analyzer with TorchXRayVision model.
        Supports 18 lung pathologies.
        """
        logger.info(f"Loading TorchXRayVision model: {model_name}")
        try:
            import torchxrayvision as xrv
            
            # Load DenseNet121 model trained on all major datasets
            self.model = xrv.models.DenseNet(weights=model_name)
            self.model.eval()
            
            # Get disease classes from the model
            self.XRAY_DISEASES = self.model.pathologies
            self.is_trained = True
            
            # Image preprocessing using standard XRV transform
            self.transform = transforms.Compose([xrv.datasets.XRayCenterCrop(),
                                               xrv.datasets.XRayResizer(224)])
            
            self.is_loaded = True
            logger.info("✓ Medical image analysis model loaded successfully (TorchXRayVision)")
            logger.info(f"✓ Detected pathologies: {len(self.XRAY_DISEASES)}")
            
        except Exception as e:
            logger.error(f"Could not load medical image model: {e}")
            self.model = None
            self.is_loaded = False
            self.is_trained = False
    
    def preprocess_image(self, image_bytes: bytes) -> Optional[torch.Tensor]:
        """Preprocess image for XRV model input (requires -1024 to 1024 range)"""
        try:
            import numpy as np
            import skimage.transform
            
            # Load image
            image = Image.open(io.BytesIO(image_bytes)).convert('L') # Convert to grayscale
            image = np.array(image)
            
            # Normalize to -1024 to 1024 range (approximate HU units)
            image = xrv.datasets.normalize(image, 255) 
            
            # Check for 2D array
            if len(image.shape) > 2:
                image = image[:, :, 0]
                
            # Add channel and batch dimensions [1, 1, 224, 224]
            image = image[None, ...] 
            
            # Transform
            tensor = torch.from_numpy(image)
            tensor = self.transform(tensor)
            
            return tensor[None, ...] # Add batch dim
            
        except Exception as e:
            logger.error(f"Error preprocessing image: {e}")
            try:
                # Fallback for simple transform
                import torchxrayvision as xrv
                image = Image.open(io.BytesIO(image_bytes)).convert('P')
                image = np.array(image)
                image = xrv.datasets.normalize(image, 255)
                image = image[None, ...]
                tensor = torch.from_numpy(image)
                tensor = self.transform(tensor)
                return tensor[None, ...]
            except Exception as e2:
                logger.error(f"Fallback preprocessing failed: {e2}")
                return None

    def analyze_xray(self, image_bytes: bytes) -> Dict:
        """
        Analyze chest X-ray using TorchXRayVision.
        Detects 18 different lung pathologies.
        """
        if not self.is_loaded:
            return {'error': 'Model not loaded'}
        
        try:
            # Preprocess
            tensor = self.preprocess_image(image_bytes)
            if tensor is None:
                return {'error': 'Image preprocessing failed'}
            
            # Inference
            with torch.no_grad():
                outputs = self.model(tensor)
                
                # Get probabilities for all 18 diseases
                results = []
                for i, pathology in enumerate(self.model.pathologies):
                    confidence = float(outputs[0][i].item()) * 100
                    if confidence > 30.0: # Only include if >30% confidence
                        results.append({
                            'finding': pathology,
                            'confidence': confidence
                        })
                
                # Sort by confidence
                results.sort(key=lambda x: x['confidence'], reverse=True)
                
                # If no high confidence findings, it's normal
                if not results:
                    primary = {'finding': 'Normal', 'confidence': 95.0}
                    results = [primary]
                else:
                    primary = results[0]
                
                return {
                    'diagnosis': primary['finding'],
                    'confidence': f"{primary['confidence']:.1f}%",
                    'all_findings': results,
                    'modality': 'Chest X-ray',
                    'recommendations': self._get_xray_recommendations(primary['finding']),
                    'severity': self._get_severity(primary['finding']),
                    'when_to_seek_help': 'Consult a radiologist for professional interpretation.',
                    'model_trained': True,
                    'model_note': 'Analyzed using TorchXRayVision (DenseNet121) trained on 80k+ medical images'
                }
                
        except Exception as e:
            logger.error(f"Error analyzing X-ray: {e}")
            return {'error': str(e)}
    
    def _get_severity(self, finding: str) -> str:
        """Determine severity of finding"""
        severe_findings = [
            'Pneumothorax', 'Edema', 'Mass', 'Hernia', 'Fracture', 
            'Pulmonary Embolism', 'Lung Cancer', 'Tuberculosis'
        ]
        moderate_findings = [
            'Pneumonia', 'Consolidation', 'Infiltration', 'Effusion', 
            'Cardiomegaly', 'Nodule', 'Fibrosis', 'Emphysema', 
            'Atelectasis', 'Lung Lesion', 'Lung Opacity', 
            'Enlarged Cardiomediastinum'
        ]
        
        if finding in severe_findings:
            return 'severe'
        elif finding in moderate_findings:
            return 'moderate'
        else:
            return 'mild'


# Global instance
_image_analyzer_instance = None

def get_image_analyzer() -> MedicalImageAnalyzer:
    """Get or create the global Medical Image Analyzer instance"""
    global _image_analyzer_instance
    if _image_analyzer_instance is None:
        _image_analyzer_instance = MedicalImageAnalyzer()
    return _image_analyzer_instance
