import os
import shutil
import tempfile
from typing import Dict, Any, Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from PIL import Image

from app.services.parsing_service import parsing_service
from app.services.ats_service import ats_service
from app.services.llm_service import llm_service
from app.services.eval_service import eval_service
from app.services.ocr_service import ocr_service

router = APIRouter(prefix="/api/v1", tags=["Multimodal Document Intelligence"])


@router.get("/health")
async def health_check():
    return {"status": "online", "system": "Multimodal Document Intelligence API", "version": "2.0.0"}


@router.post("/ocr/extract")
async def extract_ocr(
    file: UploadFile = File(...),
    preferred_engine: str = Form("trocr")
):
    """
    Extract raw text from PDF/Image using TrOCR or Donut.
    """
    try:
        image = Image.open(file.file).convert("RGB")
        res = ocr_service.process_image(image, preferred_engine=preferred_engine)
        return res
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process document image: {str(e)}")


@router.post("/resume/parse")
async def parse_resume(file: UploadFile = File(...)):
    """
    Parse resume into structured JSON sections using LayoutLMv3.
    """
    temp_dir = tempfile.mkdtemp()
    file_path = os.path.join(temp_dir, file.filename)
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        result = parsing_service.parse_resume_file(file_path)
        return result
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@router.post("/ats/score")
async def score_ats(
    resume_text: str = Form(...),
    job_description: str = Form(...)
):
    """
    Calculate semantic ATS score, embedding similarity, and skill gap matrix.
    """
    res = ats_service.evaluate(resume_text, job_description)
    return res


@router.post("/qa/ask")
async def question_answering(
    file: UploadFile = File(...),
    question: str = Form(...),
    resume_text: str = Form("")
):
    """
    Visual Document QA using Qwen2-VL / LLaVA and RAG context.
    """
    try:
        image = Image.open(file.file).convert("RGB")
        ans = llm_service.answer_question(image, question, resume_text=resume_text)
        return ans
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"QA process error: {str(e)}")


@router.post("/resume/rewrite")
async def rewrite_resume(
    resume_text: str = Form(...),
    job_description: str = Form("")
):
    """
    Rewrite resume using local fine-tuned LLM (Qwen2.5/Llama-3).
    """
    res = llm_service.rewrite_resume(resume_text, job_description)
    return res


@router.get("/evaluation/benchmark")
async def benchmark_models():
    """
    Execute model benchmarking suite comparing TrOCR vs Donut and BGE vs E5.
    """
    return eval_service.run_full_benchmark()
