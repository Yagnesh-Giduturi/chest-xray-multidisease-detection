"""Safe file and image validation. This checks image integrity, not clinical suitability."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import warnings
from PIL import Image, UnidentifiedImageError

ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".dcm", ".dicom"}
MAX_IMAGE_PIXELS = 100_000_000


class ImageValidationError(ValueError):
    pass


def validate_image_bytes(data: bytes, filename: str, max_bytes: int) -> tuple[Image.Image, str]:
    suffix = Path(filename or "upload").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise ImageValidationError("Unsupported file type. Upload JPG, JPEG, PNG, or DICOM.")
    if not data:
        raise ImageValidationError("The uploaded file is empty.")
    if len(data) > max_bytes:
        raise ImageValidationError(f"File exceeds the {max_bytes // (1024 * 1024)} MB upload limit.")
    if suffix in {".dcm", ".dicom"}:
        try:
            import pydicom
            from pydicom.pixel_data_handlers.util import apply_voi_lut
        except ImportError as exc:
            raise ImageValidationError("DICOM support is optional; install pydicom to read this file.") from exc
        try:
            ds = pydicom.dcmread(BytesIO(data))
            rows, cols = int(getattr(ds, "Rows", 0)), int(getattr(ds, "Columns", 0))
            frames = int(getattr(ds, "NumberOfFrames", 1) or 1)
            if rows < 1 or cols < 1 or rows * cols * frames > MAX_IMAGE_PIXELS:
                raise ImageValidationError("DICOM dimensions are missing or exceed the supported pixel limit.")
            arr = apply_voi_lut(ds.pixel_array, ds)
            import numpy as np
            arr = np.asarray(arr, dtype="float32")
            lo, hi = float(arr.min()), float(arr.max())
            if hi - lo <= 1:
                raise ImageValidationError("DICOM pixel data has no usable intensity variation and appears blank.")
            arr = (255 * (arr - lo) / (hi - lo)).astype("uint8") if hi > lo else np.zeros_like(arr, dtype="uint8")
            image = Image.fromarray(arr)
            if str(getattr(ds, "PhotometricInterpretation", "")) == "MONOCHROME1":
                image = Image.eval(image, lambda p: 255 - p)
            return image, "readable_dicom"
        except ImageValidationError:
            raise
        except Exception as exc:
            raise ImageValidationError("The DICOM file could not be decoded or has no pixel data.") from exc
    try:
        with warnings.catch_warnings():
            # Enforce this module's explicit cap below Pillow's implicit warning threshold.
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as src:
                if src.width < 64 or src.height < 64:
                    raise ImageValidationError("Image dimensions are too small for analysis (minimum 64 x 64).")
                if src.width * src.height > MAX_IMAGE_PIXELS:
                    raise ImageValidationError("Image dimensions exceed the 100 megapixel safety limit.")
                src.verify()
        image = Image.open(BytesIO(data)).convert("L")
        lo, hi = image.getextrema()
        if hi - lo <= 1:
            raise ImageValidationError("Image has no usable intensity variation and appears blank.")
        return image, "readable_raster_image"
    except Image.DecompressionBombError as exc:
        raise ImageValidationError("Image dimensions exceed the 100 megapixel safety limit.") from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageValidationError("The uploaded file is not a readable image.") from exc
