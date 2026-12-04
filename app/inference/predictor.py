"""Checkpoint-backed inference. No fallback or fabricated prediction path exists."""
from __future__ import annotations
import torch
from app.config import settings
from app.models import build_model
from app.preprocessing.transforms import preprocess_image


class Predictor:
    def __init__(self, checkpoint_path=None, device="auto"):
        self.checkpoint_path = checkpoint_path or settings.checkpoint_path
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device)
        self.model = None; self.metadata = None
        if self.checkpoint_path.exists(): self._load()

    @property
    def available(self): return self.model is not None

    def _load(self):
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        classes = checkpoint.get("classes")
        if not classes: raise ValueError("Checkpoint does not include its trained class labels.")
        model_name = checkpoint.get("model_name", "densenet121")
        model = build_model(model_name, len(classes), pretrained=False)
        model.load_state_dict(checkpoint.get("state_dict", checkpoint))
        model.to(self.device).eval()
        self.model, self.metadata = model, checkpoint

    def predict(self, image):
        if not self.available: raise RuntimeError("No trained checkpoint is available. Train a model first.")
        x = preprocess_image(image, int(self.metadata.get("image_size", settings.image_size))).unsqueeze(0).to(self.device)
        with torch.no_grad(): probs = self.model(x).sigmoid()[0].cpu().tolist()
        classes = self.metadata["classes"]
        thresholds = self.metadata.get("thresholds", {})
        rows=[]
        for label, probability in zip(classes, probs):
            threshold = float(thresholds.get(label, settings.threshold_default))
            rows.append({"disease": label, "probability": float(probability), "threshold": threshold,
                         "classification": "positive" if probability >= threshold else "negative"})
        positive = [r for r in rows if r["classification"] == "positive"]
        near = [r for r in rows if abs(r["probability"] - r["threshold"]) <= .05]
        abnormal = [r for r in positive if r["disease"].lower() != "normal"]
        normal_positive = any(r["disease"].lower() == "normal" for r in positive)
        status = "abnormal" if abnormal else "normal" if normal_positive else "uncertain"
        if near: status = "uncertain"
        return {"predictions": rows, "overall_status": status, "uncertainty_note": "Scores near decision thresholds, unsupported classes, and distribution shift can make this result uncertain." if status == "uncertain" else None,
                "model_name": self.metadata.get("model_name"), "model_version": self.metadata.get("model_version", "unknown"),
                "explanation_available": True}

    def info(self):
        if not self.available:
            return {"available": False, "model_name": settings.model_name, "model_version": settings.model_version,
                    "supported_classes": [], "device": str(self.device), "gpu_available": torch.cuda.is_available(),
                    "message": "No trained model checkpoint is installed. Train a model using the documented patient-level pipeline."}
        return {"available": True, "model_name": self.metadata.get("model_name"), "model_version": self.metadata.get("model_version", "unknown"),
                "supported_classes": self.metadata["classes"], "image_size": self.metadata.get("image_size"),
                "device": str(self.device), "gpu_available": torch.cuda.is_available(),
                "training_info": self.metadata.get("training_info", {})}
