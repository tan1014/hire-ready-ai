# Model Checkpoints Directory

This directory stores persisted model weights, LoRA adapter weights, and FAISS index binaries:

- `lora_adapter/`: Saved PEFT / QLoRA adapter checkpoints trained via `scripts/train_lora.py`.
- `faiss_index.bin`: Persistent FAISS vector index binary.
- `faiss_index.bin.meta.pkl`: Pickled metadata dictionary mapping vector indices to text chunks.
- `benchmark_results.json`: Output of empirical model benchmark executions.
