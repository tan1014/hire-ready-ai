import pytest
from app.pipelines.ats_pipeline import ATSEnginePipeline
from app.vector_db.faiss_store import FAISSVectorStore
import numpy as np


def test_ats_similarity_pipeline():
    pipeline = ATSEnginePipeline()
    resume = "Senior PyTorch Deep Learning Developer skilled in Transformers, FAISS, Docker, FastAPI."
    jd = "Looking for PyTorch Machine Learning Engineer proficient in Transformers, FAISS, Docker."

    res = pipeline.evaluate_ats_match(resume, jd)
    assert res["ats_score"] > 50.0
    assert "matched_skills" in res
    assert "missing_skills" in res


def test_faiss_vector_store():
    store = FAISSVectorStore(dimension=1024)
    vectors = np.random.randn(5, 1024).astype(np.float32)
    meta = [{"id": i, "text_snippet": f"snippet_{i}"} for i in range(5)]

    store.add_vectors(vectors, meta)
    assert store.index.ntotal == 5

    query = np.random.randn(1, 1024).astype(np.float32)
    results = store.search(query, top_k=2)
    assert len(results) == 2
    assert "similarity_score" in results[0]
