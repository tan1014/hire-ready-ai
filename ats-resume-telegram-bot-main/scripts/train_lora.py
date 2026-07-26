import argparse
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.training.lora_trainer import QLoRATrainer
from app.configs.settings import settings


def main():
    parser = argparse.ArgumentParser(description="QLoRA Fine-Tuning CLI Script")
    parser.add_argument("--dataset", type=str, default="datasets/template_dataset.json", help="Path to JSON dataset")
    parser.add_argument("--model", type=str, default=settings.LLM_MODEL, help="Base model name/path")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--output_dir", type=str, default="checkpoints/lora_adapter", help="Output directory")

    args = parser.parse_args()

    trainer = QLoRATrainer(base_model_name=args.model, output_dir=args.output_dir)
    res = trainer.train(dataset_path=args.dataset, epochs=args.epochs, learning_rate=args.lr)
    print("Fine-tuning completed:", res)


if __name__ == "__main__":
    main()
