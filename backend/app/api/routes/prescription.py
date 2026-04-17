from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import Dict, Any
import logging

from app.ml.prescription_analyzer import get_prescription_analyzer

router = APIRouter()
logger = logging.getLogger(__name__)

@router.post("/analyze", response_model=Dict[str, Any])
async def analyze_prescription(file: UploadFile = File(...)):
    """
    Analyze a prescription image uploaded by the user.
    Extracts medicines, dosage, and instructions using OCR.
    """
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read image
        contents = await file.read()
        
        # Get analyzer instance
        analyzer = get_prescription_analyzer()
        
        # Analyze
        result = analyzer.analyze_prescription(contents)
        
        if 'error' in result:
            raise HTTPException(status_code=500, detail=result['error'])
            
        return result
        
    except Exception as e:
        logger.error(f"Error processing prescription upload: {e}")
        raise HTTPException(status_code=500, detail=str(e))
