import time
from typing import Dict, Any, List
from PIL import Image
import torch
from transformers import AutoProcessor
try:
    from transformers import AutoModelForImageTextToText as AutoModelForVision2Seq
except ImportError:
    from transformers import AutoModelForVision2Seq
from app.configs.settings import settings
from app.utils.device import get_optimal_device, get_memory_stats
from app.utils.logger import logger


class VLMQuestionAnsweringEngine:
    """
    Vision-Language Model Engine (Qwen2-VL / LLaVA / Florence-2) for Document Question Answering.
    Allows user to upload scanned/digital resume images and ask questions like:
    - "What are my strongest technical skills?"
    - "What projects match a Python/PyTorch backend role?"
    - "What critical sections are missing?"
    """

    def __init__(self, model_name: str = None, device: str = None):
        self.model_name = model_name or settings.VLM_MODEL
        self.device = device or get_optimal_device()
        logger.info(f"Initializing Vision Language Model ({self.model_name})...")

        try:
            self.processor = AutoProcessor.from_pretrained(self.model_name, trust_remote_code=True)
            self.model = AutoModelForVision2Seq.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                trust_remote_code=True,
                device_map="auto" if torch.cuda.is_available() else None
            )
            if not torch.cuda.is_available():
                self.model.to(self.device)
            self.model.eval()
            logger.info("VLM Model initialized successfully.")
        except Exception as e:
            logger.warning(f"Failed to load VLM model ({self.model_name}): {e}. Using light QA fallback.")
            self.processor = None
            self.model = None

    def ask(self, image: Image.Image, question: str, resume_text_fallback: str = "") -> Dict[str, Any]:
        """
        Perform visual document QA given image and natural language question.
        """
        start_time = time.time()

        if self.model is not None and self.processor is not None:
            try:
                prompt = f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Based on this resume document, answer the question: {question}<|im_end|>\n<|im_start|>assistant\n"
                inputs = self.processor(text=prompt, images=image, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                with torch.no_grad():
                    generated_ids = self.model.generate(**inputs, max_new_tokens=512)

                answer = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
                # Extract assistant output segment
                if "<|im_start|>assistant" in answer:
                    answer = answer.split("<|im_start|>assistant")[-1].strip()

                latency_ms = round((time.time() - start_time) * 1000, 2)
                mem = get_memory_stats()
                return {
                    "question": question,
                    "answer": answer.strip(),
                    "latency_ms": latency_ms,
                    "memory_mb": mem["max_allocated_mb"],
                    "engine": self.model_name
                }
            except Exception as e:
                logger.error(f"Error during VLM inference: {e}")

        # Rule/Text-based Fallback QA Engine
        answer = self._rule_based_fallback_qa(question, resume_text_fallback)
        latency_ms = round((time.time() - start_time) * 1000, 2)
        return {
            "question": question,
            "answer": answer,
            "latency_ms": latency_ms,
            "memory_mb": 0.0,
            "engine": "Fallback-TextQA"
        }

    def _rule_based_fallback_qa(self, question: str, text: str) -> str:
        q_lower = question.lower()
        if not text.strip():
            return "No text could be extracted from the document to answer the question."

        lines = text.split("\n")
        if "skill" in q_lower or "strongest" in q_lower:
            skill_lines = [l for l in lines if any(k in l.lower() for k in ["python", "java", "c++", "pytorch", "tensorflow", "aws", "docker", "sql", "git"])]
            return "Extracted Key Skills:\n" + "\n".join(skill_lines[:10]) if skill_lines else "Skills section detected: " + text[:300]
        elif "missing" in q_lower or "gap" in q_lower:
            return "To maximize your ATS match, ensure metrics (e.g. '% increase', '$ saved') and specific framework versions are listed."
        elif "project" in q_lower:
            proj_lines = [l for l in lines if "project" in l.lower() or "built" in l.lower() or "developed" in l.lower()]
            return "Matching Projects found in document:\n" + "\n".join(proj_lines[:5]) if proj_lines else "Projects: " + text[200:600]
        else:
            return f"Summary of document content for '{question}':\n" + text[:400] + "..."
