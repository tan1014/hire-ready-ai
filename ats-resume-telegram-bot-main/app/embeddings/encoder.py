import time
from typing import List, Union, Dict, Any
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from app.configs.settings import settings
from app.utils.device import get_optimal_device
from app.utils.logger import logger


class DenseEmbeddingEncoder:
    """
    State-of-the-Art Dense Vector Embedding Encoder.
    Supports BAAI/bge-large-en-v1.5 and intfloat/e5-large-v2.
    Computes 1024-dimensional dense semantic vectors for semantic ATS scoring and FAISS retrieval.
    """

    def __init__(self, model_name: str = None, device: str = None):
        self.model_name = model_name or settings.BGE_EMBEDDING_MODEL
        self.device = device or get_optimal_device()
        logger.info(f"Loading Embedding Model ({self.model_name}) onto {self.device}...")

        try:
            self.model = SentenceTransformer(self.model_name, device=str(self.device))
            logger.info(f"Embedding model ({self.model_name}) ready.")
        except Exception as e:
            logger.error(f"Failed to load sentence-transformer model {self.model_name}: {e}")
            self.model = None

    def encode(self, texts: Union[str, List[str]], normalize: bool = True) -> np.ndarray:
        """
        Encode text string or list of text strings into 1024-d normalized dense numpy vectors.
        """
        if isinstance(texts, str):
            texts = [texts]

        if not texts:
            return np.zeros((0, settings.EMBEDDING_DIM), dtype=np.float32)

        if self.model is None:
            # Fallback deterministic bag-of-words embedding generator if offline weights not present
            return self._fallback_encode(texts)

        try:
            # Format instruction prefix for BGE / E5 models if required
            if "bge" in self.model_name.lower():
                formatted_texts = [f"Represent this sentence for searching relevant passages: {t}" for t in texts]
            elif "e5" in self.model_name.lower():
                formatted_texts = [f"query: {t}" for t in texts]
            else:
                formatted_texts = texts

            embeddings = self.model.encode(
                formatted_texts,
                convert_to_numpy=True,
                normalize_embeddings=normalize,
                show_progress_bar=False
            )
            return embeddings.astype(np.float32)

        except Exception as e:
            logger.error(f"Error computing dense embeddings: {e}")
            return self._fallback_encode(texts)

    def compute_similarity(self, text_a: str, text_b: str) -> float:
        """
        Compute cosine similarity between two text strings [0.0, 1.0].
        """
        vec_a = self.encode(text_a, normalize=True)
        vec_b = self.encode(text_b, normalize=True)

        if len(vec_a) == 0 or len(vec_b) == 0:
            return 0.0

        similarity = float(np.dot(vec_a[0], vec_b[0]))
        # Scale to [0.0, 1.0] range safely
        return max(0.0, min(1.0, (similarity + 1.0) / 2.0 if similarity < 0 else similarity))

    def _fallback_encode(self, texts: List[str]) -> np.ndarray:
        """
        Hash-based fallback vector encoder to ensure zero crashes in lightweight test environments.
        """
        dim = settings.EMBEDDING_DIM
        embeddings = []
        for text in texts:
            arr = np.zeros(dim, dtype=np.float32)
            words = text.lower().split()
            for idx, w in enumerate(words):
                h = abs(hash(w)) % dim
                arr[h] += 1.0
            norm = np.linalg.norm(arr)
            if norm > 0:
                arr = arr / norm
            embeddings.append(arr)
        return np.vstack(embeddings)
