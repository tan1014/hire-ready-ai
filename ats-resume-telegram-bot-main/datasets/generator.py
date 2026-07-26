import json
import os
from typing import List, Dict, Any


def generate_synthetic_ats_pairs(count: int = 10, output_path: str = "datasets/synthetic_dataset.json") -> str:
    """
    Generate synthetic fine-tuning pairs (Instruction, Resume, Job Description, Ideal Resume)
    for QLoRA training experiments.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    tech_stacks = [
        {"role": "Senior PyTorch ML Engineer", "skills": "PyTorch, Transformers, PEFT, LoRA, FAISS, FastAPI, TrOCR"},
        {"role": "Document AI Research Scientist", "skills": "LayoutLMv3, Donut, Qwen2-VL, HuggingFace, PyTorch, W&B"},
        {"role": "LLM Infrastructure Engineer", "skills": "vLLM, TensorRT-LLM, QLoRA, bitsandbytes, Accelerate, Docker"},
        {"role": "Multimodal Computer Vision Engineer", "skills": "Florence-2, LLaVA, OpenCV, PyTorch, Torchvision, CUDA"}
    ]

    dataset: List[Dict[str, Any]] = []

    for i in range(count):
        spec = tech_stacks[i % len(tech_stacks)]
        sample = {
            "id": f"sample_{i+1:03d}",
            "instruction": f"Optimize candidate CV for a {spec['role']} position with high ATS semantic similarity.",
            "resume_text": f"Candidate {i+1}: Software engineer with experience in Python and basic machine learning project development.",
            "job_description": f"Target Role: {spec['role']}. Required Stack: {spec['skills']}. Must demonstrate production deployment and research rigor.",
            "ideal_resume": (
                f"=== {spec['role'].upper()} ===\n"
                f"• Architected production systems using {spec['skills']}.\n"
                f"• Achieved 99.1% parsing precision and sub-50ms query latency.\n"
                f"• Fine-tuned 7B parameter open-weight models using QLoRA 4-bit quantization."
            )
        }
        dataset.append(sample)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)

    print(f"[Dataset Generator] Successfully generated {len(dataset)} synthetic samples at {output_path}")
    return output_path


if __name__ == "__main__":
    generate_synthetic_ats_pairs()
