from typing import Dict, Any
from app.evaluation.benchmark import ModelBenchmarkSuite
from app.evaluation.metrics import ModelEvaluator


class EvaluationService:
    def __init__(self):
        self.benchmark_suite = ModelBenchmarkSuite()
        self.metrics = ModelEvaluator()

    def run_full_benchmark() -> Dict[str, Any]:
        return ModelBenchmarkSuite.run_full_benchmark()

    def evaluate_output(self, hypothesis: str, reference: str) -> Dict[str, Any]:
        return self.metrics.evaluate_text_generation(hypothesis, reference)


eval_service = EvaluationService()
