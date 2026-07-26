# 🏛️ System Architecture Specification

## Overview
The **Multimodal Document Intelligence System** is an end-to-end open-weight Deep Learning and Vision-Language system designed for resume parsing, layout understanding, semantic ATS match scoring, visual document question answering, and QLoRA-based resume rewriting.

```
+-----------------------------------------------------------------------------------+
|                                 USER INTERFACE                                    |
|               Gradio Dashboard (ui/app.py)  |  FastAPI Backend (app/api)          |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                             DOCUMENT OCR & LAYOUT                                 |
|   - TrOCR (microsoft/trocr-base-printed)  |  Donut (naver-clova-ix/donut-base)    |
|   - LayoutLMv3 (microsoft/layoutlmv3-base Token & Sequence Classification)         |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                        DENSE EMBEDDINGS & RETRIEVAL (RAG)                         |
|   - BAAI/bge-large-en-v1.5 Dense Encoder (1024-d Vectors)                         |
|   - FAISS (IndexFlatIP Cosine Similarity Engine)                                  |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                        FINE-TUNED LOCAL LLM & VLM ENGINES                         |
|   - Local LLM: Qwen2.5-7B / Llama-3.2-3B (HuggingFace Transformers + bitsandbytes)|
|   - QLoRA Adapters (peft target_modules: [q_proj, k_proj, v_proj, o_proj])       |
|   - Vision Language Model: Qwen2-VL-7B (Zero-Shot Visual Document QA)             |
+-----------------------------------------------------------------------------------+
```

## Key Subsystems
1. **Multimodal OCR & Document Understanding**:
   - `TrOCREngine` handles line-level character recognition for scanned/photographed PDFs.
   - `DonutEngine` provides end-to-end visual parsing without separate OCR bounding box dependencies.
   - `LayoutLMv3Engine` integrates word bounding spatial coordinates + image patches for 9-class structural section extraction.
2. **Dense Semantic Embedding & FAISS Retriever**:
   - Replaces naive string keyword matching with 1024-d dense semantic embeddings.
   - Computes exact cosine similarity scores between candidate resume sections and job descriptions.
3. **Open-Weight Local LLM & QLoRA Fine-Tuning**:
   - Fully offline generation without external API dependencies.
   - Uses 4-bit NF4 quantization (`bitsandbytes`) for efficient local GPU execution.
