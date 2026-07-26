import time
import re
from typing import Dict, Any, List
from app.embeddings.encoder import DenseEmbeddingEncoder
from app.utils.logger import logger


class ATSEnginePipeline:
    """
    Production ATS Scoring & Skill Gap Pipeline.
    Uses dense semantic vector embeddings (BGE / E5) instead of simple string keyword matching.
    """

    def __init__(self, embedding_model_name: str = None):
        self.encoder = DenseEmbeddingEncoder(model_name=embedding_model_name)

    def analyze_job_description(self, jd_text: str) -> Dict[str, List[str]]:
        """
        Extract key requirements (skills, tools, education, experience) from Job Description.
        """
        words = re.findall(r"\b[A-Za-z0-9+#.-]+\b", jd_text)
        
        # Technical keywords dictionary taxonomy
        known_skills = [
            "python", "pytorch", "tensorflow", "transformers", "lora", "peft", "qlora",
            "fastapi", "docker", "kubernetes", "faiss", "aws", "gcp", "azure", "sql",
            "postgresql", "c++", "java", "react", "git", "ci/cd", "rest api", "system design",
            "deep learning", "nlp", "computer vision", "ocr", "trocr", "layoutlmv3", "llm"
        ]

        jd_lower = jd_text.lower()
        extracted_skills = [s for s in known_skills if s in jd_lower]

        return {
            "required_skills": extracted_skills[:15],
            "preferred_skills": extracted_skills[15:],
            "tools": [s for s in extracted_skills if s in ["docker", "git", "faiss", "aws", "kubernetes"]],
            "full_keywords": list(set(w.lower() for w in words if len(w) > 3))[:40]
        }

    def evaluate_ats_match(self, resume_text: str, jd_text: str) -> Dict[str, Any]:
        """
        Calculate semantic similarity ATS score and detailed skill gap matrix.
        """
        start_time = time.time()
        if not resume_text.strip() or not jd_text.strip():
            return {
                "ats_score": 0.0,
                "semantic_similarity": 0.0,
                "missing_skills": [],
                "missing_projects": [],
                "matched_skills": []
            }

        # Step 1: Compute Dense Semantic Vector Embedding Cosine Similarity
        semantic_sim = self.encoder.compute_similarity(resume_text, jd_text)
        ats_score = round(semantic_sim * 100, 2)

        # Step 2: Extract JD skills and find gaps
        jd_analysis = self.analyze_job_description(jd_text)
        required_skills = jd_analysis["required_skills"]

        resume_lower = resume_text.lower()
        matched_skills = [s for s in required_skills if s in resume_lower]
        missing_skills = [s for s in required_skills if s not in resume_lower]

        # Project gap recommendation
        missing_projects = []
        if any(k in missing_skills for k in ["pytorch", "deep learning", "transformers"]):
            missing_projects.append("Multimodal Document AI Pipeline with PyTorch & LayoutLMv3")
        if any(k in missing_skills for k in ["faiss", "rag", "vector search"]):
            missing_projects.append("Low-Latency Sub-50ms Vector Search Engine using BGE Embeddings & FAISS")

        latency_ms = round((time.time() - start_time) * 1000, 2)

        return {
            "ats_score": max(15.0, ats_score),  # Realistic base baseline
            "semantic_similarity": round(semantic_sim, 4),
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "missing_projects": missing_projects,
            "latency_ms": latency_ms
        }
