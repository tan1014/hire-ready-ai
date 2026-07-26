from typing import Dict, Any
from app.pipelines.document_pipeline import DocumentParserPipeline


class DocumentParsingService:
    def __init__(self):
        self.pipeline = DocumentParserPipeline()

    def parse_resume_file(self, file_path: str) -> Dict[str, Any]:
        return self.pipeline.process_document(file_path)


parsing_service = DocumentParsingService()
