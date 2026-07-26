import sentencepiece
import tiktoken
from typing import Optional
# Ensure tokenizer backends are available before loading TrOCR

import time
from typing import Dict, Any, List
from PIL import Image
import torch
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    DonutProcessor,
)
from app.configs.settings import settings
from app.utils.device import get_optimal_device, get_memory_stats
from app.utils.logger import logger


class TrOCREngine:
    """
    Microsoft TrOCR Transformer Engine for optical character recognition
    on scanned & photographed document images.
    """

    def __init__(self, model_name: str = None, device: str = None):
        self.model_name = model_name or settings.TROCR_MODEL
        self.device = device or get_optimal_device()
        logger.info(f"Loading TrOCR model ({self.model_name}) onto device {self.device}...")
        
        try:
            # Import tokenizer backends (already imported at module level)
            self.processor = TrOCRProcessor.from_pretrained(self.model_name)
            self.model = VisionEncoderDecoderModel.from_pretrained(self.model_name).to(self.device)
            self.model.eval()
            logger.info("TrOCR model initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize TrOCR: {e}")
            self.processor = None
            self.model = None

    def recognize(self, image: Image.Image) -> Dict[str, Any]:
        """
        Run OCR on a single image.
        Returns text, latency_ms, and memory_mb.
        """
        if self.model is None or self.processor is None:
            return {"text": "", "latency_ms": 0.0, "error": "TrOCR model not loaded."}

        start_time = time.time()
        try:
            pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.to(self.device)
            with torch.no_grad():
                generated_ids = self.model.generate(pixel_values, max_new_tokens=512)
            generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            latency_ms = round((time.time() - start_time) * 1000, 2)
            mem_stats = get_memory_stats()
            return {
                "text": generated_text.strip(),
                "latency_ms": latency_ms,
                "memory_mb": mem_stats["max_allocated_mb"],
                "model": "TrOCR"
            }
        except Exception as e:
            logger.error(f"Error running TrOCR: {e}")
            return {"text": "", "latency_ms": 0.0, "error": str(e), "model": "TrOCR"}


class DonutEngine:
    """
    Naver Donut OCR-free Document Transformer Engine for visual document understanding.
    """

    def __init__(self, model_name: str = None, device: str = None):
        self.model_name = model_name or settings.DONUT_MODEL
        self.device = device or get_optimal_device()
        logger.info(f"Loading Donut model ({self.model_name}) onto device {self.device}...")

        try:
            self.processor = DonutProcessor.from_pretrained(self.model_name)
            self.model = VisionEncoderDecoderModel.from_pretrained(self.model_name).to(self.device)
            self.model.eval()
            logger.info("Donut model initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize Donut model: {e}")
            self.processor = None
            self.model = None

    def parse_document(self, image: Image.Image, prompt: str = "Extract text from resume.") -> Dict[str, Any]:
        """
        Run Donut End-to-End Document Parsing.
        """
        if self.model is None or self.processor is None:
            return {"text": "", "latency_ms": 0.0, "error": "Donut model not loaded."}

        start_time = time.time()
        try:
            decoder_input_ids = self.processor.tokenizer(
                f"<s_docvqa><s_question>{prompt}</s_question><s_answer>",
                add_special_tokens=False,
                return_tensors="pt"
            ).input_ids.to(self.device)

            pixel_values = self.processor(image, return_tensors="pt").pixel_values.to(self.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    pixel_values,
                    decoder_input_ids=decoder_input_ids,
                    max_length=self.model.decoder.config.max_position_embeddings,
                    early_stopping=True,
                    pad_token_id=self.processor.tokenizer.pad_token_id,
                    eos_token_id=self.processor.tokenizer.eos_token_id,
                )

            seq = self.processor.batch_decode(outputs, skip_special_tokens=True)[0]
            clean_text = seq.replace("<s_docvqa>", "").replace("<s_answer>", "").strip()
            latency_ms = round((time.time() - start_time) * 1000, 2)
            mem_stats = get_memory_stats()
            return {
                "text": clean_text,
                "latency_ms": latency_ms,
                "memory_mb": mem_stats["max_allocated_mb"],
                "model": "Donut"
            }
        except Exception as e:
            logger.error(f"Error running Donut: {e}")
            return {"text": "", "latency_ms": 0.0, "error": str(e), "model": "Donut"}


class MultimodalOCREngine:
    """
    Unified manager capable of running TrOCR, Donut, and comparing performance.
    """

    def __init__(self, use_trocr: bool = True, use_donut: bool = True):
        self.trocr = TrOCREngine() if use_trocr else None
        self.donut = DonutEngine() if use_donut else None

    def process_image(self, image: Image.Image, preferred_engine: str = "trocr") -> Dict[str, Any]:
        """
        Process document image using selected engine with fallback.
        """
        if preferred_engine.lower() == "donut" and self.donut:
            res = self.donut.parse_document(image)
            if not res.get("error"):
                return res
        
        if self.trocr:
            return self.trocr.recognize(image)
        elif self.donut:
            return self.donut.parse_document(image)
        
        return {"text": "", "latency_ms": 0.0, "error": "No OCR engine loaded."}

    def compare_engines(self, image: Image.Image) -> Dict[str, Any]:
        """
        Run both TrOCR and Donut on the same image to compare outputs & latency.
        """
        trocr_res = self.trocr.recognize(image) if self.trocr else {}
        donut_res = self.donut.parse_document(image) if self.donut else {}
        return {
            "trocr": trocr_res,
            "donut": donut_res
        }
