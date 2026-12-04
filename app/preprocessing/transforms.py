"""Consistent grayscale preprocessing and conservative training augmentation."""
from __future__ import annotations
from PIL import Image, ImageEnhance
import random
import numpy as np
import torch


def preprocess_image(image: Image.Image, size: int = 224) -> torch.Tensor:
    """Aspect-preserving resize, centered pad, and ImageNet normalization for 1->3 channels."""
    image = image.convert("L")
    w, h = image.size
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    image = image.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("L", (size, size), color=0)
    canvas.paste(image, ((size - nw) // 2, (size - nh) // 2))
    array = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).unsqueeze(0).repeat(3, 1, 1)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (tensor - mean) / std


def training_transform(image: Image.Image, size: int = 224, horizontal_flip: bool = False) -> torch.Tensor:
    image = image.convert("L")
    if random.random() < 0.5:
        image = image.rotate(random.uniform(-5, 5), resample=Image.Resampling.BILINEAR, translate=(random.randint(-4, 4), random.randint(-4, 4)), fillcolor=0)
    if horizontal_flip and random.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if random.random() < 0.5:
        image = ImageEnhance.Contrast(image).enhance(random.uniform(0.9, 1.1))
    if random.random() < 0.5:
        image = ImageEnhance.Brightness(image).enhance(random.uniform(0.9, 1.1))
    return preprocess_image(image, size)
