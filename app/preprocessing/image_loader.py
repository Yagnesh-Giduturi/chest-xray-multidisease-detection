"""Image decoding helpers."""
from pathlib import Path
from PIL import Image
from app.utils.validation import validate_image_bytes


def load_image(path: str | Path, max_bytes: int = 100 * 1024 * 1024) -> Image.Image:
    path = Path(path)
    image, _ = validate_image_bytes(path.read_bytes(), path.name, max_bytes)
    return image
