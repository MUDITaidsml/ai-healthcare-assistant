"""
Prescription Analyzer Module
Uses OCR to extract text from prescription images and parses medical information.
"""
import logging
import io
import re
from typing import Dict, List, Optional
from PIL import Image
import numpy as np

logger = logging.getLogger(__name__)

class PrescriptionAnalyzer:
    """
    Analyzes prescription images to extract medicine details.
    Uses PaddleOCR for text detection and recognition.
    """
    
    def __init__(self):
        self.ocr = None
        self.is_loaded = False
        self._initialize_model()
        
    def _initialize_model(self):
        """Initialize PaddleOCR model"""
        try:
            from paddleocr import PaddleOCR
            # Initialize OCR for English, using CPU for compatibility (or GPU if available)
            self.ocr = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)
            self.is_loaded = True
            logger.info("✓ Prescription OCR model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load OCR model: {e}")
            self.is_loaded = False

    def analyze_prescription(self, image_bytes: bytes) -> Dict:
        """
        Analyze prescription image and extract structured data.
        """
        if not self.is_loaded:
            return {'error': 'OCR model not loaded'}
            
        try:
            # Convert bytes to numpy array for PaddleOCR
            image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            img_array = np.array(image)
            
            # Run OCR
            result = self.ocr.ocr(img_array, cls=True)
            
            if not result or not result[0]:
                return {'error': 'No text detected in image'}
            
            # Extract raw lines
            raw_lines = [line[1][0] for line in result[0]]
            full_text = "\n".join(raw_lines)
            
            # Parse medical info
            medicines = self._extract_medicines(raw_lines)
            
            return {
                'raw_text': full_text,
                'medicines': medicines,
                'doctor_info': self._extract_doctor_info(raw_lines),
                'patient_info': self._extract_patient_info(raw_lines),
                'confidence': f"{self._calculate_confidence(result):.1f}%"
            }
            
        except Exception as e:
            logger.error(f"Error analyzing prescription: {e}")
            return {'error': str(e)}

    def _extract_medicines(self, lines: List[str]) -> List[Dict]:
        """
        Heuristic parsing to identify probable medicines and dosages.
        Looks for patterns like 'mg', 'tab', 'cap', dosage instructions.
        """
        medicines = []
        
        # Regex patterns for medicine detection
        dosage_pattern = re.compile(r'\d+\s*(mg|ml|g|mcg|iu)', re.IGNORECASE)
        form_pattern = re.compile(r'(tab|cap|inj|syr|oint|gel|drops)', re.IGNORECASE)
        freq_pattern = re.compile(r'(od|bd|bid|tds|tid|qid|sos|hs)', re.IGNORECASE)
        
        for line in lines:
            line_lower = line.lower()
            
            # Simple heuristic: If it has dosage or form, it's likely a medicine
            has_dosage = dosage_pattern.search(line_lower)
            has_form = form_pattern.search(line_lower)
            has_freq = freq_pattern.search(line_lower)
            
            if has_dosage or has_form or (len(line) > 3 and has_freq):
                medicines.append({
                    'name': line,  # Ideally use NER here to extracting just name
                    'dosage': has_dosage.group(0) if has_dosage else None,
                    'frequency': has_freq.group(0).upper() if has_freq else None,
                    'type': has_form.group(0) if has_form else 'Medicine'
                })
                
        return medicines

    def _extract_doctor_info(self, lines: List[str]) -> Dict:
        """Extract doctor details (Dr. Name, Hospital)"""
        info = {'name': None, 'hospital': None}
        for line in lines[:5]: # Check first few lines
            if 'dr.' in line.lower() or 'doctor' in line.lower():
                info['name'] = line
            elif 'hospital' in line.lower() or 'clinic' in line.lower():
                info['hospital'] = line
        return info

    def _extract_patient_info(self, lines: List[str]) -> Dict:
        """Extract patient details (Name, Age)"""
        info = {'name': None, 'age': None}
        name_pattern = re.compile(r'(name|patient|mr\.|mrs\.|ms\.)\s*:?\s*([a-zA-Z\s]+)', re.IGNORECASE)
        age_pattern = re.compile(r'(\d+)\s*(yrs|years|y/o)', re.IGNORECASE)
        
        for line in lines:
            name_match = name_pattern.search(line)
            if name_match:
                info['name'] = name_match.group(2).strip()
            
            age_match = age_pattern.search(line)
            if age_match:
                info['age'] = age_match.group(1)
                
        return info

    def _calculate_confidence(self, result) -> float:
        """Calculate average OCR confidence score"""
        try:
            scores = [line[1][1] for line in result[0]]
            return sum(scores) / len(scores) * 100 if scores else 0.0
        except:
            return 0.0

# Global instance
_prescription_analyzer = None

def get_prescription_analyzer() -> PrescriptionAnalyzer:
    global _prescription_analyzer
    if _prescription_analyzer is None:
        _prescription_analyzer = PrescriptionAnalyzer()
    return _prescription_analyzer
