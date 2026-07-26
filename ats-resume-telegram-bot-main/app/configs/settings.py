from pydantic_settings import BaseSettings
from pydantic import Field
import os
from typing import Optional


class AppSettings(BaseSettings):
    APP_NAME: str = "Multimodal Document Intelligence ATS System"
    VERSION: str = "2.0.0"
    DEBUG: bool = False
    
    # Device & Execution Config
    DEVICE: str = Field(default="cpu", description="Device type: cuda, cpu, or mps")
    LOAD_IN_4BIT: bool = Field(default=False, description="Use bitsandbytes 4-bit quantization for local models (GPU only)")
    USE_FLASH_ATTENTION: bool = Field(default=False, description="Enable Flash Attention 2 if hardware supports")
    
    # Model Repositories (HuggingFace) - Lightweight CPU-compatible defaults
    TROCR_MODEL: str = "microsoft/trocr-base-printed"
    DONUT_MODEL: str = "naver-clova-ix/donut-base-finetuned-docvqa"
    LAYOUTLM_MODEL: str = "microsoft/layoutlmv3-base"
    VLM_MODEL: str = "Qwen/Qwen2-VL-2B-Instruct"  # 2B is practical on CPU
    LLM_MODEL: str = "Qwen/Qwen2.5-0.5B-Instruct"  # Tiny 0.5B — loads fast, no GPU needed
    FALLBACK_LLM_MODEL: str = "Qwen/Qwen2.5-0.5B-Instruct"

    # Lazy loading — set True to skip heavy model loading at startup
    LAZY_LOAD_OCR: bool = Field(default=True, description="Load OCR models only on first use")
    LAZY_LOAD_LLM: bool = Field(default=True, description="Load LLM only on first use")
    LAZY_LOAD_VLM: bool = Field(default=True, description="Load VLM only on first use")
    
    # Embeddings
    BGE_EMBEDDING_MODEL: str = "BAAI/bge-large-en-v1.5"
    E5_EMBEDDING_MODEL: str = "intfloat/e5-large-v2"
    
    # Vector Database
    FAISS_INDEX_PATH: str = os.path.join("checkpoints", "faiss_index.bin")
    EMBEDDING_DIM: int = 1024
    
    # Fine-Tuning Configs
    LORA_R: int = 16
    LORA_ALPHA: int = 32
    LORA_DROPOUT: float = 0.05
    BATCH_SIZE: int = 2
    GRADIENT_ACCUMULATION_STEPS: int = 4
    LEARNING_RATE: float = 2e-4
    NUM_EPOCHS: int = 3
    
    # Tracking
    WANDB_PROJECT: str = "ats-document-intelligence"
    MLFLOW_TRACKING_URI: str = "sqlite:///mlflow.db"

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = AppSettings()
