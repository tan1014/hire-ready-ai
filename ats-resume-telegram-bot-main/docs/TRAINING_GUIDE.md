# 🏋️ Model Training & Benchmark Execution Guide

Complete instructions for training, benchmarking, and evaluating models in the repository.

---

## 1. Running Synthetic Dataset Generation
```bash
python datasets/generator.py
```

---

## 2. Launching QLoRA Training
```bash
python scripts/train_lora.py --dataset datasets/synthetic_dataset.json --epochs 3
```

---

## 3. Running Model Benchmarks
```bash
python scripts/benchmark_models.py
```

---

## 4. Running System Evaluation & Metrics
```bash
python scripts/run_eval.py
```
