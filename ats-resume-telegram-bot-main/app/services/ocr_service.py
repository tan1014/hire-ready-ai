from PIL import Image
from typing import Dict, Any, Optional
from app.models.ocr_models import MultimodalOCREngine
from app.utils.logger import logger


class OCRService:
    def __init__(self):
        self._engine: Optional[MultimodalOCREngine] = None

    @property
    def engine(self) -> MultimodalOCREngine:
        if self._engine is None:
            logger.info("Lazy-loading MultimodalOCREngine for OCR services...")
            self._engine = MultimodalOCREngine()
        return self._engine

    def process_image(self, image: Image.Image, preferred_engine: str = "trocr") -> Dict[str, Any]:
        return self.engine.process_image(image, preferred_engine=preferred_engine)

    def compare_ocr_engines(self, image: Image.Image) -> Dict[str, Any]:
        return self.engine.compare_engines(image)


ocr_service = OCRService()
