import json
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.evaluation.benchmark import ModelBenchmarkSuite


def main():
    print("=== Multimodal Document Intelligence System Benchmark ===")
    results = ModelBenchmarkSuite.run_full_benchmark()
    print(json.dumps(results, indent=2))

    out_file = "checkpoints/benchmark_results.json"
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved benchmark results to {out_file}")


if __name__ == "__main__":
    main()
