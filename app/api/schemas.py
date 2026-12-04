from typing import Literal
from pydantic import BaseModel, Field
from typing import Literal


class DiseasePrediction(BaseModel):
    disease: str
    probability: float
    threshold: float
    classification: Literal["positive", "negative"]


class PredictionResponse(BaseModel):
    image_id: str
    image_validation: str
    overall_status: Literal["normal", "abnormal", "uncertain"]
    predictions: list[DiseasePrediction]
    model_name: str
    model_version: str
    explanation_available: bool
    uncertainty_note: str | None = None
    medical_disclaimer: str = "AI research output. Not a medical diagnosis."
    prediction_timestamp: str
    limitations: list[str]
    gradcam_classes: list[str]


class TrainingStartRequest(BaseModel):
    csv_path: str
    image_root: str
    classes: list[str] = Field(min_length=1, max_length=20)
    model: Literal["densenet121", "resnet50", "efficientnet_b0"] = "densenet121"
    epochs: int = Field(default=20, ge=1, le=200)
    batch_size: int = Field(default=16, ge=1, le=128)
    learning_rate: float = Field(default=0.0001, gt=0, le=0.1)
    patience: int = Field(default=5, ge=1, le=30)
    pretrained: bool = False
    uncertain_policy: Literal["mask", "negative", "positive"] = "mask"
    horizontal_flip: bool = False
    image_size: int = Field(default=224, ge=64, le=1024)
    loss: Literal["bce", "focal"] = "bce"
