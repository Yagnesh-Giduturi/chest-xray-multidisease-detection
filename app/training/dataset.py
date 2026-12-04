"""CSV-backed multi-label dataset. Empty and uncertain labels remain masked."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import Dataset
from app.preprocessing.transforms import preprocess_image, training_transform
from app.preprocessing.image_loader import load_image


def parse_label(value, uncertain_policy: str = "mask") -> tuple[float, float]:
    if pd.isna(value) or str(value).strip() == "":
        return 0.0, 0.0
    val = str(value).strip().lower()
    if val in {"1", "1.0", "true", "positive", "yes"}:
        return 1.0, 1.0
    if val in {"0", "0.0", "false", "negative", "no"}:
        return 0.0, 1.0
    if val in {"-1", "-1.0", "uncertain", "u"}:
        if uncertain_policy == "negative":
            return 0.0, 1.0
        if uncertain_policy == "positive":
            return 1.0, 1.0
        if uncertain_policy == "mask":
            return 0.0, 0.0
    raise ValueError(f"Unrecognized label value {value!r}; use 0, 1, -1/uncertain, or blank.")


class ChestXrayDataset(Dataset):
    def __init__(self, csv_path: str | Path, classes: list[str], image_root: str | Path | None = None,
                 size: int = 224, train: bool = False, uncertain_policy: str = "mask",
                 horizontal_flip: bool = False):
        self.frame = pd.read_csv(csv_path)
        missing = {"image_path", "patient_id", *classes} - set(self.frame.columns)
        if missing:
            raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")
        self.root = Path(image_root) if image_root else Path(csv_path).resolve().parent
        self.classes, self.size, self.train = classes, size, train
        self.uncertain_policy, self.horizontal_flip = uncertain_policy, horizontal_flip

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        path = Path(str(row["image_path"]))
        if not path.is_absolute():
            path = self.root / path
        try:
            image = load_image(path)
        except Exception as exc:
            raise RuntimeError(f"Could not read image at row {index}: {path}") from exc
        vals = [parse_label(row[c], self.uncertain_policy) for c in self.classes]
        targets = torch.tensor([v[0] for v in vals], dtype=torch.float32)
        known = torch.tensor([v[1] for v in vals], dtype=torch.float32)
        transform = training_transform if self.train else preprocess_image
        if self.train:
            image_tensor = transform(image, self.size, self.horizontal_flip)
        else:
            image_tensor = transform(image, self.size)
        return image_tensor, targets, known
