import time
from typing import Dict, Any, List
from PIL import Image
from app.embeddings.encoder import DenseEmbeddingEncoder
from app.vector_db.faiss_store import FAISSVectorStore
from app.models.llm_model import LocalLLMEngine
from app.models.vlm_model import VLMQuestionAnsweringEngine
from app.utils.logger import logger


class RAGAugmentedPipeline:
    """
    Retrieval Augmented Generation (RAG) Pipeline.
    Indexes candidate experience & project chunks into FAISS vector database.
    Retrieves top semantic matches to augment Local LLM (Qwen2.5 / Llama-3) & VLM (Qwen2-VL) context.
    Models are loaded lazily on first use to prevent blocking app startup.
    """

    def __init__(self):
        self.encoder = DenseEmbeddingEncoder()
        self.vector_store = FAISSVectorStore(dimension=1024)
        self._llm = None   # Lazy loaded
        self._vlm = None   # Lazy loaded

    @property
    def llm(self):
        if self._llm is None:
            logger.info("Lazy-loading Local LLM on first use...")
            self._llm = LocalLLMEngine()
        return self._llm

    @property
    def vlm(self):
        if self._vlm is None:
            logger.info("Lazy-loading VLM on first use...")
            self._vlm = VLMQuestionAnsweringEngine()
        return self._vlm

    def index_resume_content(self, resume_text: str, candidate_id: str = "cand_001") -> int:
        """
        Chunk resume text, generate dense embeddings, and store in FAISS index.
        """
        lines = [l.strip() for l in resume_text.split("\n") if len(l.strip()) > 15]
        if not lines:
            return 0

        embeddings = self.encoder.encode(lines)
        metadata_list = [
            {"candidate_id": candidate_id, "text_snippet": line, "line_index": idx}
            for idx, line in enumerate(lines)
        ]

        self.vector_store.add_vectors(embeddings, metadata_list)
        return len(lines)

    def retrieve_relevant_snippets(self, query: str, top_k: int = 3) -> List[str]:
        """
        Query FAISS for semantic matches.
        """
        query_vec = self.encoder.encode(query)
        if len(query_vec) == 0:
            return []
        matches = self.vector_store.search(query_vec, top_k=top_k)
        return [m["text_snippet"] for m in matches if "text_snippet" in m]

    def ask_document_qa(self, image: Image.Image, question: str, resume_text: str = "") -> Dict[str, Any]:
        """
        Multimodal visual QA using VLM + RAG snippets.
        """
        # Retrieve RAG snippets
        snippets = self.retrieve_relevant_snippets(question, top_k=3)
        context = "\n".join(snippets)
        augmented_question = f"{question}\nRelevant Context: {context}" if context else question

        return self.vlm.ask(image, augmented_question, resume_text_fallback=resume_text)

    def generate_ats_optimized_resume(self, resume_text: str, job_description: str = "") -> Dict[str, Any]:
        """
        Generate ATS-optimized resume using fine-tuned open-weight local LLM.
        """
        return self.llm.rewrite_resume(resume_text, job_description)
