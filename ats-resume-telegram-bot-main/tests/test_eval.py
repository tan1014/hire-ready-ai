import pytest
from app.evaluation.metrics import ModelEvaluator


def test_evaluator_metrics():
    evaluator = ModelEvaluator()
    hyp = "PyTorch ML Engineer experienced in Transformers and FAISS."
    ref = "PyTorch ML Engineer experienced in Transformers and FAISS search."

    gen_res = evaluator.evaluate_text_generation(hyp, ref)
    assert gen_res["rouge1"] > 50.0
    assert gen_res["bleu"] > 0.0

    ocr_res = evaluator.evaluate_ocr_accuracy(hyp, ref)
    assert ocr_res["cer"] < 0.3
    assert ocr_res["accuracy_pct"] > 70.0
