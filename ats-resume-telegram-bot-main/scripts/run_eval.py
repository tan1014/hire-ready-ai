import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.evaluation.metrics import ModelEvaluator
from experiments.ablation import run_ablation_study


def main():
    evaluator = ModelEvaluator()
    print("=== Text Generation Metrics Evaluation ===")
    hyp = "Architected PyTorch deep learning pipeline for multimodal document AI with QLoRA fine-tuning and FAISS retrieval."
    ref = "Engineered PyTorch deep learning system for document understanding using LayoutLMv3, QLoRA, and FAISS."
    metrics = evaluator.evaluate_text_generation(hyp, ref)
    print("Generation Metrics:", metrics)

    print("\n=== OCR Accuracy Metrics Evaluation ===")
    ocr_out = "SENIOR AI RESEARCH ENGINEER PyTorch Transformers LayoutLMv3"
    gt_out = "SENIOR AI RESEARCH ENGINEER PyTorch Transformers LayoutLMv3 FAISS"
    ocr_metrics = evaluator.evaluate_ocr_accuracy(ocr_out, gt_out)
    print("OCR Metrics:", ocr_metrics)

    print("\n=== Running System Ablation Study ===")
    ablation = run_ablation_study()
    print("Ablation Study Output:", ablation)


if __name__ == "__main__":
    main()
