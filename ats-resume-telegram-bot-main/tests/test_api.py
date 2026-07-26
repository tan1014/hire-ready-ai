import pytest
from fastapi.testclient import TestClient
from app.api.main import app

client = TestClient(app)


def test_health_check_endpoint():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "version" in data


def test_ats_score_endpoint():
    payload = {
        "resume_text": "Senior PyTorch Engineer with Transformers experience.",
        "job_description": "Seeking PyTorch Engineer for deep learning role."
    }
    response = client.post("/api/v1/ats/score", data=payload)
    assert response.status_code == 200
    data = response.json()
    assert "ats_score" in data
    assert "matched_skills" in data
