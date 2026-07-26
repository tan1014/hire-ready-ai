import json
import os
from typing import Dict, Any, List
import torch
from torch.utils.data import Dataset
from datasets import Dataset as HFDataset
from app.utils.logger import logger


class ATSFineTuningDataset(Dataset):
    """
    PyTorch Dataset for fine-tuning open-weight LLMs (Qwen2.5/Llama-3) on ATS Resume Optimization.
    Dataset Schema:
    {
       "instruction": str,
       "resume_text": str,
       "job_description": str,
       "ideal_resume": str
    }
    """

    def __init__(self, json_path: str, tokenizer=None, max_length: int = 1024):
        self.json_path = json_path
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data: List[Dict[str, Any]] = []

        if os.path.exists(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                self.data = json.load(f)
            logger.info(f"Loaded {len(self.data)} samples from {json_path}")
        else:
            logger.warning(f"Dataset path {json_path} does not exist. Initializing with template sample.")
            self.data = [self._generate_template_sample()]

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.data[idx]
        formatted_prompt = (
            f"<|im_start|>system\nYou are an expert ATS Resume Writing AI.<|im_end|>\n"
            f"<|im_start|>user\n{item['instruction']}\n\nORIGINAL RESUME:\n{item['resume_text']}\n\nTARGET JOB:\n{item['job_description']}<|im_end|>\n"
            f"<|im_start|>assistant\n{item['ideal_resume']}<|im_end|>"
        )

        if self.tokenizer is not None:
            encoding = self.tokenizer(
                formatted_prompt,
                truncation=True,
                max_length=self.max_length,
                padding="max_length",
                return_tensors="pt"
            )
            input_ids = encoding["input_ids"].squeeze(0)
            attention_mask = encoding["attention_mask"].squeeze(0)
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100
            return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

        return {"text": formatted_prompt}

    def to_hf_dataset(self) -> HFDataset:
        """
        Convert to HuggingFace Datasets object for SFTTrainer compatibility.
        """
        formatted_list = []
        for item in self.data:
            text = (
                f"<|im_start|>system\nYou are an expert ATS Resume Writing AI.<|im_end|>\n"
                f"<|im_start|>user\n{item['instruction']}\n\nORIGINAL RESUME:\n{item['resume_text']}\n\nTARGET JOB:\n{item['job_description']}<|im_end|>\n"
                f"<|im_start|>assistant\n{item['ideal_resume']}<|im_end|>"
            )
            formatted_list.append({"text": text})
        return HFDataset.from_list(formatted_list)

    def _generate_template_sample(self) -> Dict[str, str]:
        return {
            "instruction": "Rewrite candidate resume to maximize ATS match score for Senior PyTorch AI Engineer role.",
            "resume_text": "Software Dev with 3 years Python experience. Worked on Flask APIs and basic machine learning scripts.",
            "job_description": "Seeking Senior ML Engineer with deep knowledge of PyTorch, Transformers, LLM fine-tuning (LoRA), FAISS vector search, and FastAPI.",
            "ideal_resume": "=== SENIOR ML & PYTORCH ENGINEER ===\n• Architected end-to-end PyTorch deep learning pipelines with HuggingFace Transformers and QLoRA fine-tuning.\n• Built low-latency vector retrieval system using FAISS and BGE embeddings processing 1M+ vectors.\n• Deployed high-throughput FastAPI inference services with 4-bit quantization."
        }
