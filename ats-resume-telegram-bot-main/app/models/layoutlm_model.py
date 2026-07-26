from typing import Dict, Any, List, Optional
import torch
from PIL import Image
from transformers import (
    LayoutLMv3Processor,
    LayoutLMv3ForSequenceClassification,
    LayoutLMv3ForTokenClassification,
)
from app.configs.settings import settings
from app.utils.device import get_optimal_device
from app.utils.logger import logger

RESUME_SECTIONS = [
    "HEADER",
    "EDUCATION",
    "EXPERIENCE",
    "PROJECTS",
    "SKILLS",
    "CERTIFICATIONS",
    "ACHIEVEMENTS",
    "LANGUAGES",
    "PUBLICATIONS"
]


class LayoutLMv3Engine:
    """
    Microsoft LayoutLMv3 Multimodal Document Understanding Engine.
    Combines text, bounding box spatial information, and visual features to extract structured sections.
    """

    def __init__(self, model_name: str = None, device: str = None):
        self.model_name = model_name or settings.LAYOUTLM_MODEL
        self.device = device or get_optimal_device()
        self.labels = RESUME_SECTIONS
        self.id2label = {i: label for i, label in enumerate(self.labels)}
        self.label2id = {label: i for i, label in enumerate(self.labels)}

        logger.info(f"Initializing LayoutLMv3 ({self.model_name}) on {self.device}...")
        try:
            self.processor = LayoutLMv3Processor.from_pretrained(
                self.model_name,
                apply_ocr=False  # We feed our own extracted bounding boxes/tokens
            )
            self.model = LayoutLMv3ForTokenClassification.from_pretrained(
                self.model_name,
                num_labels=len(self.labels),
                id2label=self.id2label,
                label2id=self.label2id,
                ignore_mismatched_sizes=True
            ).to(self.device)
            self.model.eval()
            logger.info("LayoutLMv3 initialized successfully.")
        except Exception as e:
            logger.warning(f"Could not load custom token classification head for LayoutLMv3: {e}. Fallback enabled.")
            self.processor = None
            self.model = None

    def extract_structured_sections(
        self, image: Image.Image, words: List[str], boxes: List[List[int]]
    ) -> Dict[str, List[str]]:
        """
        Classify tokens into structured resume sections:
        Education, Experience, Projects, Skills, Certifications, etc.
        """
        if not words or not boxes:
            return self._heuristic_section_parse("\n".join(words) if words else "")

        if self.model is None or self.processor is None:
            return self._heuristic_section_parse(" ".join(words))

        try:
            encoding = self.processor(
                image,
                words,
                boxes=boxes,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=512
            )

            input_ids = encoding["input_ids"].to(self.device)
            bbox = encoding["bbox"].to(self.device)
            pixel_values = encoding["pixel_values"].to(self.device)

            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, bbox=bbox, pixel_values=pixel_values)
                logits = outputs.logits
                predictions = logits.argmax(-1).squeeze(0).cpu().numpy()

            structured_sections: Dict[str, List[str]] = {section: [] for section in RESUME_SECTIONS}
            
            # Map predicted token labels back to word strings
            for word_idx, pred_label_id in enumerate(predictions[:len(words)]):
                label_name = self.id2label.get(int(pred_label_id), "EXPERIENCE")
                if label_name in structured_sections:
                    structured_sections[label_name].append(words[word_idx])

            return structured_sections

        except Exception as e:
            logger.error(f"LayoutLMv3 inference error ({e}). Using heuristic parsing fallback.")
            return self._heuristic_section_parse(" ".join(words))

    def _heuristic_section_parse(self, full_text: str) -> Dict[str, List[str]]:
        """
        Robust heuristic fallback parser when LayoutLM weight loading or OCR boxes are missing.
        """
        sections: Dict[str, List[str]] = {s: [] for s in RESUME_SECTIONS}
        current_section = "EXPERIENCE"

        lines = full_text.split("\n")
        for line in lines:
            line_clean = line.strip()
            if not line_clean:
                continue

            upper = line_clean.upper()
            if "EDUCATION" in upper or "ACADEMIC" in upper or "DEGREE" in upper:
                current_section = "EDUCATION"
            elif "SKILL" in upper or "TECHNOLOGIES" in upper or "COMPETENCIES" in upper:
                current_section = "SKILLS"
            elif "PROJECT" in upper:
                current_section = "PROJECTS"
            elif "EXPERIENCE" in upper or "EMPLOYMENT" in upper or "WORK HISTORY" in upper:
                current_section = "EXPERIENCE"
            elif "CERTIF" in upper or "TRAINING" in upper:
                current_section = "CERTIFICATIONS"
            elif "ACHIEVE" in upper or "AWARD" in upper or "HONOR" in upper:
                current_section = "ACHIEVEMENTS"
            elif "PUBLICATION" in upper or "PAPER" in upper:
                current_section = "PUBLICATIONS"
            elif "LANGUAGE" in upper:
                current_section = "LANGUAGES"
            else:
                sections[current_section].append(line_clean)

        return sections
