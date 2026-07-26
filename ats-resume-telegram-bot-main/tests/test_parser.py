import pytest
from PIL import Image
from app.models.layoutlm_model import LayoutLMv3Engine


def test_layoutlm_heuristic_fallback():
    engine = LayoutLMv3Engine()
    sample_text = (
        "JOHN DOE\n"
        "EDUCATION\n"
        "B.S. Computer Science, Stanford University\n"
        "EXPERIENCE\n"
        "Software Engineer at Google\n"
        "SKILLS\n"
        "Python, PyTorch, Transformers, Docker"
    )
    sections = engine._heuristic_section_parse(sample_text)
    assert "EDUCATION" in sections
    assert "EXPERIENCE" in sections
    assert "SKILLS" in sections
    assert len(sections["SKILLS"]) > 0
