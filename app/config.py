"""Central configuration for training, inference, and the API."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]


def _load_env_file() -> None:
    """Load simple KEY=VALUE settings from project .env without overriding process env."""
    env_path = ROOT_DIR / ".env"
    if not env_path.is_file(): return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line: continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


_load_env_file()

DEFAULT_CLASSES = (
    "Pneumonia", "Tuberculosis", "Cardiomegaly", "Pleural Effusion",
    "Atelectasis", "Lung Opacity", "Edema", "Consolidation", "Pneumothorax", "Normal",
)


@dataclass(frozen=True)
class Settings:
    image_size: int = int(os.getenv("IMAGE_SIZE", "224"))
    max_upload_bytes: int = int(os.getenv("MAX_UPLOAD_BYTES", str(20 * 1024 * 1024)))
    checkpoint_path: Path = Path(os.getenv("MODEL_CHECKPOINT", str(ROOT_DIR / "artifacts/checkpoints/best.pt")))
    metrics_path: Path = Path(os.getenv("EVALUATION_FILE", str(ROOT_DIR / "artifacts/metrics/evaluation.json")))
    device: str = os.getenv("DEVICE", "auto")
    model_name: str = os.getenv("MODEL_NAME", "densenet121")
    model_version: str = os.getenv("MODEL_VERSION", "untrained")
    uncertain_policy: str = os.getenv("UNCERTAIN_POLICY", "mask")
    threshold_default: float = float(os.getenv("THRESHOLD_DEFAULT", "0.5"))
    cors_origins: tuple[str, ...] = tuple(v.strip() for v in os.getenv("CORS_ORIGINS", "").split(",") if v.strip())
    training_api_token: str = os.getenv("TRAINING_API_TOKEN", "")


settings = Settings()
