from typing import Dict, Any
from PIL import Image
from app.pipelines.rag_pipeline import RAGAugmentedPipeline


class LLMService:
    def __init__(self):
        self.rag = RAGAugmentedPipeline()

    def rewrite_resume(self, resume_text: str, job_description: str = "") -> Dict[str, Any]:
        return self.rag.generate_ats_optimized_resume(resume_text, job_description)

    def answer_question(self, image: Image.Image, question: str, resume_text: str = "") -> Dict[str, Any]:
        return self.rag.ask_document_qa(image, question, resume_text=resume_text)


llm_service = LLMService()
