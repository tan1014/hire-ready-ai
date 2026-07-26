import os
import pickle
from typing import List, Dict, Any, Tuple
import numpy as np
import faiss
from app.configs.settings import settings
from app.utils.logger import logger


class FAISSVectorStore:
    """
    Production FAISS Vector Database Manager.
    Indexes candidate resume sections, skill profiles, and job requirements for similarity retrieval.
    """

    def __init__(self, dimension: int = 1024, index_path: str = None):
        self.dimension = dimension
        self.index_path = index_path or settings.FAISS_INDEX_PATH
        
        # Use IndexFlatIP (Inner Product on L2-normalized vectors = Cosine Similarity)
        self.index = faiss.IndexFlatIP(self.dimension)
        self.metadata_store: List[Dict[str, Any]] = []

        # Attempt auto-restore if index exists
        if os.path.exists(self.index_path):
            self.load_index()

    def add_vectors(self, embeddings: np.ndarray, metadata_list: List[Dict[str, Any]]) -> None:
        """
        Add batch of dense vector embeddings and associated metadata to FAISS index.
        """
        if len(embeddings) == 0:
            return

        assert embeddings.shape[1] == self.dimension, f"Embedding dim {embeddings.shape[1]} != index dim {self.dimension}"

        # Ensure float32 and L2 normalization
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        self.metadata_store.extend(metadata_list)
        logger.info(f"Added {len(embeddings)} vectors to FAISS index. Total index count: {self.index.ntotal}")

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search FAISS index for top_k most similar vectors.
        """
        if self.index.ntotal == 0:
            return []

        if query_embedding.ndim == 1:
            query_embedding = np.expand_dims(query_embedding, axis=0)

        query_copy = query_embedding.astype(np.float32).copy()
        faiss.normalize_L2(query_copy)

        scores, indices = self.index.search(query_copy, min(top_k, self.index.ntotal))

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < len(self.metadata_store) and idx >= 0:
                meta = self.metadata_store[idx].copy()
                meta["similarity_score"] = float(score)
                meta["rank"] = rank + 1
                results.append(meta)

        return results

    def save_index(self, path: str = None) -> str:
        """
        Persist FAISS index binary and metadata array to disk.
        """
        target_path = path or self.index_path
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        
        faiss.write_index(self.index, target_path)
        meta_path = target_path + ".meta.pkl"
        with open(meta_path, "wb") as f:
            pickle.dump(self.metadata_store, f)

        logger.info(f"FAISS index and metadata saved to {target_path}")
        return target_path

    def load_index(self, path: str = None) -> bool:
        """
        Load FAISS index binary and metadata array from disk.
        """
        target_path = path or self.index_path
        meta_path = target_path + ".meta.pkl"

        if os.path.exists(target_path) and os.path.exists(meta_path):
            try:
                self.index = faiss.read_index(target_path)
                with open(meta_path, "rb") as f:
                    self.metadata_store = pickle.load(f)
                logger.info(f"Loaded FAISS index with {self.index.ntotal} vectors from {target_path}")
                return True
            except Exception as e:
                logger.error(f"Error loading FAISS index: {e}")
                return False
        return False
