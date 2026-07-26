# 🎯 QLoRA / PEFT Fine-Tuning Guide

This guide details how to fine-tune open-weight causal language models (Qwen2.5 / Llama-3) on ATS resume transformation datasets using **QLoRA** (Quantized Low-Rank Adaptation).

---

## 1. Environment & Requirements
Ensure PyTorch, Transformers, PEFT, and bitsandbytes are installed:
```bash
pip install -r requirements.txt
```

---

## 2. Dataset Format
Prepare your dataset in JSON format (e.g., `datasets/template_dataset.json`):
```json
[
  {
    "instruction": "Rewrite resume to maximize ATS match for Senior PyTorch AI Engineer.",
    "resume_text": "Software engineer with experience in Python and machine learning.",
    "job_description": "Seeking ML Engineer with expertise in PyTorch, Transformers, LoRA, FAISS, FastAPI.",
    "ideal_resume": "=== SENIOR PYTORCH AI ENGINEER ===\n• Architected PyTorch deep learning pipelines with PEFT/LoRA..."
  }
]
```

To generate synthetic training pairs automatically:
```bash
python datasets/generator.py
```

---

## 3. Launching Training
Run the training script via CLI:
```bash
python scripts/train_lora.py \
  --dataset datasets/synthetic_dataset.json \
  --model Qwen/Qwen2.5-7B-Instruct \
  --epochs 3 \
  --lr 0.0002 \
  --output_dir checkpoints/lora_adapter
```

---

## 4. Hyperparameter Recommendations
- **Rank ($r$)**: `16`
- **Alpha ($\alpha$)**: `32`
- **Target Modules**: `["q_proj", "k_proj", "v_proj", "o_proj"]`
- **Quantization**: 4-bit NormalFloat (`nf4`) with double quantization
- **Optimizer**: `paged_adamw_8bit`
