import os
import time
from typing import Dict, Any, List
from PIL import Image
from app.utils.pdf_utils import load_document_as_images, extract_digital_text_and_boxes
from app.models.ocr_models import MultimodalOCREngine
from app.models.layoutlm_model import LayoutLMv3Engine
from app.utils.logger import logger


class DocumentParserPipeline:
    """
    Multimodal Document Understanding Pipeline.
    Converts Scanned / Digital / Photographed Resumes into structured JSON schema using
    TrOCR, Donut, and LayoutLMv3.
    """

    def __init__(self, ocr_engine: str = "trocr"):
        self.ocr_engine_type = ocr_engine
        self.ocr = MultimodalOCREngine(use_trocr=True, use_donut=True)
        self.layoutlm = LayoutLMv3Engine()

    def process_document(self, file_path: str) -> Dict[str, Any]:
        """
        Execute end-to-end extraction and parsing pipeline on document file.
        Returns structured JSON resume schema.
        """
        start_time = time.time()
        logger.info(f"Processing document pipeline for file: {file_path}")

        # Step 1: Convert PDF/Image to PIL Images
        images = load_document_as_images(file_path)
        if not images:
            return {"error": "Could not render image from document.", "structured_resume": {}}

        full_extracted_text = []
        words = []
        boxes = []

        # Step 2: Attempt Digital PDF word/bbox extraction if PDF
        if file_path.lower().endswith(".pdf"):
            digital_data = extract_digital_text_and_boxes(file_path)
            if digital_data:
                words = [d["text"] for d in digital_data]
                boxes = [d["bbox"] for d in digital_data]
                full_extracted_text.append(" ".join(words))

        # Step 3: Run OCR for missing pages or scanned images
        if not full_extracted_text or len(" ".join(full_extracted_text)) < 50:
            for page_img in images:
                ocr_res = self.ocr.process_image(page_img, preferred_engine=self.ocr_engine_type)
                text = ocr_res.get("text", "")
                if text:
                    full_extracted_text.append(text)

        raw_text = "\n".join(full_extracted_text).strip()

        # Step 4: LayoutLMv3 Structural Parser
        first_img = images[0]
        if not words:
            words = raw_text.split()
            boxes = [[0, 0, 1000, 1000] for _ in words]

        structured_sections = self.layoutlm.extract_structured_sections(first_img, words, boxes)

        # Build clean JSON schema
        parsed_json = {
            "metadata": {
                "file_name": os.path.basename(file_path),
                "total_pages": len(images),
                "parsing_latency_ms": round((time.time() - start_time) * 1000, 2),
                "ocr_engine_used": self.ocr_engine_type
            },
            "structured_sections": {
                "header": " ".join(structured_sections.get("HEADER", [])),
                "education": structured_sections.get("EDUCATION", []),
                "experience": structured_sections.get("EXPERIENCE", []),
                "projects": structured_sections.get("PROJECTS", []),
                "skills": structured_sections.get("SKILLS", []),
                "certifications": structured_sections.get("CERTIFICATIONS", []),
                "achievements": structured_sections.get("ACHIEVEMENTS", []),
                "languages": structured_sections.get("LANGUAGES", []),
                "publications": structured_sections.get("PUBLICATIONS", [])
            },
            "raw_text": raw_text
        }

        return parsed_json
