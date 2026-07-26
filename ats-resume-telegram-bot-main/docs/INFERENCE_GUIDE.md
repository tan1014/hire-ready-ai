# 🚀 Model Inference Guide

The Multimodal Document Intelligence System supports both REST API endpoints (FastAPI) and an interactive web user interface (Gradio).

---

## 1. Launching FastAPI Server
To start the REST API backend:
```bash
uvicorn app.api.main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive Swagger API documentation is available at:
`http://localhost:8000/docs`

### API Endpoints
- `POST /api/v1/ocr/extract` — Extract text via TrOCR / Donut
- `POST /api/v1/resume/parse` — Structural JSON parsing via LayoutLMv3
- `POST /api/v1/ats/score` — Compute semantic ATS score & skill gaps
- `POST /api/v1/qa/ask` — Visual document QA via Qwen2-VL
- `POST /api/v1/resume/rewrite` — QLoRA LLM resume optimization
- `GET  /api/v1/evaluation/benchmark` — Run live model benchmarking

---

## 2. Launching Gradio Web UI
To start the research dashboard:
```bash
python ui/app.py
```
Open `http://localhost:7860` in your browser.
