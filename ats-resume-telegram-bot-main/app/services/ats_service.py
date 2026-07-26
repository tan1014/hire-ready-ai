from typing import Dict, Any
from app.pipelines.ats_pipeline import ATSEnginePipeline


class ATSService:
    def __init__(self):
        self.pipeline = ATSEnginePipeline()

    def evaluate(self, resume_text: str, job_description: str) -> Dict[str, Any]:
        return self.pipeline.evaluate_ats_match(resume_text, job_description)


ats_service = ATSService()
