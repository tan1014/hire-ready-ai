import pytest
from PIL import Image
from app.models.ocr_models import MultimodalOCREngine


def test_ocr_engine_initialization():
    engine = MultimodalOCREngine(use_trocr=True, use_donut=False)
    assert engine is not None


def test_ocr_process_image():
    img = Image.new("RGB", (400, 200), color=(255, 255, 255))
    engine = MultimodalOCREngine()
    res = engine.process_image(img)
    assert isinstance(res, dict)
    assert "text" in res
    assert "latency_ms" in res
