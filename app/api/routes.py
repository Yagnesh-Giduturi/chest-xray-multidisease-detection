"""API endpoints; only model-backed results are ever returned as predictions."""
from __future__ import annotations
from io import BytesIO
from pathlib import Path
import asyncio, json, logging, os, re, secrets, sys, uuid
from datetime import datetime, timezone
import sys as _sys
import pandas as pd
from fastapi import APIRouter, File, HTTPException, Request, UploadFile, Header
from fastapi.responses import Response
from PIL import Image
from app.api.schemas import PredictionResponse
from app.api.schemas import TrainingStartRequest
from app.config import settings, ROOT_DIR
from app.inference.predictor import Predictor
from app.explainability.gradcam import gradcam_overlay
from app.preprocessing.transforms import preprocess_image
from app.utils.validation import validate_image_bytes, ImageValidationError

router = APIRouter()
logger = logging.getLogger(__name__)


async def _decode(file: UploadFile):
    data = await file.read(settings.max_upload_bytes + 1)
    try: return validate_image_bytes(data, file.filename or "upload.png", settings.max_upload_bytes)
    except ImageValidationError as exc: raise HTTPException(415, str(exc)) from exc


@router.post("/predict", response_model=PredictionResponse)
async def predict(request: Request, file: UploadFile = File(...)):
    predictor = request.app.state.predictor
    if not predictor.available: raise HTTPException(503, "No trained model checkpoint is available. See README.md for training instructions.")
    image, validation = await _decode(file)
    try: result = predictor.predict(image)
    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(500, "Prediction failed. Check server logs for details.")
    return {"image_id": str(uuid.uuid4()), "image_validation": validation,
            "prediction_timestamp": datetime.now(timezone.utc).isoformat(),
            "limitations": ["Research output only; not clinically validated.", "Image integrity checks do not confirm chest X-ray modality.", "Model performance may shift across sites and populations."],
            "gradcam_classes": [r["disease"] for r in result["predictions"] if r["classification"] == "positive"], **result}


@router.post("/explain")
async def explain(request: Request, disease: str, file: UploadFile = File(...)):
    predictor = request.app.state.predictor
    if not predictor.available: raise HTTPException(503, "No trained model checkpoint is available.")
    image, _ = await _decode(file)
    classes = predictor.metadata["classes"]
    if disease not in classes: raise HTTPException(422, f"Unsupported class. Choose one of: {', '.join(classes)}")
    try:
        x = preprocess_image(image, int(predictor.metadata.get("image_size", settings.image_size))).unsqueeze(0)
        overlay = gradcam_overlay(predictor.model, x, classes.index(disease), image, predictor.device)
        buffer = BytesIO(); overlay.save(buffer, format="PNG")
        heatmap_dir = ROOT_DIR / "artifacts" / "heatmaps"; heatmap_dir.mkdir(parents=True, exist_ok=True)
        reference = f"{uuid.uuid4().hex}_{classes.index(disease)}.png"
        (heatmap_dir / reference).write_bytes(buffer.getvalue())
        return Response(buffer.getvalue(), media_type="image/png", headers={"Content-Disposition": f'attachment; filename="gradcam_{classes.index(disease)}.png"', "X-Heatmap-Reference": reference})
    except Exception:
        logger.exception("Grad-CAM generation failed")
        raise HTTPException(500, "Could not generate this Grad-CAM visualization.")


@router.get("/health")
def health(request: Request):
    predictor = request.app.state.predictor
    return {"status": "ok", "model_available": predictor.available}


@router.get("/model-info")
def model_info(request: Request): return request.app.state.predictor.info()


@router.get("/evaluation")
def evaluation(request: Request):
    metrics_path = getattr(request.app.state, "evaluation_path", settings.metrics_path)
    if not metrics_path.exists(): return {"available": False, "message": "Evaluation unavailable: model has not been trained and evaluated on a held-out test set."}
    try: return {"available": True, **json.loads(metrics_path.read_text(encoding="utf-8"))}
    except Exception as exc:
        logger.exception("Could not read evaluation metrics")
        raise HTTPException(500, "Saved evaluation file is invalid.") from exc


@router.get("/supported-classes")
def supported_classes(request: Request): return {"classes": request.app.state.predictor.info().get("supported_classes", [])}


@router.get("/training-status")
def training_status(request: Request):
    status = dict(request.app.state.training_status)
    process = getattr(request.app.state, "training_process", None)
    if status.get("state") == "running" and process is not None and process.returncode is not None:
        status["state"] = "completed" if process.returncode == 0 else "failed"
    return status


def _training_auth(token: str | None):
    expected = settings.training_api_token
    if expected and not secrets.compare_digest(token or "", expected):
        raise HTTPException(401, "Valid X-Training-Token header is required.")


def _within_datasets(path: Path) -> bool:
    try: path.resolve().relative_to((ROOT_DIR / "datasets").resolve()); return True
    except ValueError: return False


async def _run_training(request: Request, command: list[str], run_dir: Path, job_id: str):
    state = request.app.state
    state.training_status.update({"state":"running", "job_id":job_id, "started_at":datetime.now(timezone.utc).isoformat(), "epoch":0, "logs":[]})
    try:
        process_options = {"cwd": str(ROOT_DIR), "stdout": asyncio.subprocess.PIPE, "stderr": asyncio.subprocess.STDOUT}
        if _sys.platform == "win32": process_options["creationflags"] = __import__("subprocess").CREATE_NO_WINDOW
        process = await asyncio.create_subprocess_exec(*command, **process_options)
        state.training_process = process
        async for raw in process.stdout:
            line = raw.decode("utf-8", errors="replace").rstrip()
            logs = state.training_status["logs"]; logs.append(line); del logs[:-100]
            match = re.search(r"epoch\s+(\d+)/(\d+)", line, re.I)
            if match: state.training_status.update({"epoch":int(match.group(1)), "total_epochs":int(match.group(2))})
        code = await process.wait()
        state.training_status.update({"state":"completed" if code == 0 else "failed", "return_code":code,
            "finished_at":datetime.now(timezone.utc).isoformat()})
        if code == 0:
            checkpoint = run_dir / "checkpoints" / "best.pt"
            state.predictor = Predictor(checkpoint, settings.device)
            state.evaluation_path = run_dir / "metrics" / "evaluation.json"
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.exception("Training job failed")
        state.training_status.update({"state":"failed", "error":str(exc), "finished_at":datetime.now(timezone.utc).isoformat()})


@router.post("/training/start", status_code=202)
async def start_training(config: TrainingStartRequest, request: Request, x_training_token: str | None = Header(default=None)):
    _training_auth(x_training_token)
    state = request.app.state
    if state.training_status.get("state") == "running": raise HTTPException(409, "A training job is already running.")
    csv_path, image_root = Path(config.csv_path), Path(config.image_root)
    if not csv_path.is_absolute(): csv_path = ROOT_DIR / csv_path
    if not image_root.is_absolute(): image_root = ROOT_DIR / image_root
    if not _within_datasets(csv_path) or not _within_datasets(image_root):
        raise HTTPException(422, "Training data paths must be inside the project datasets directory.")
    if not csv_path.is_file() or not image_root.is_dir(): raise HTTPException(422, "CSV or image directory does not exist.")
    try:
        columns = set(pd.read_csv(csv_path, nrows=0).columns)
    except Exception as exc: raise HTTPException(422, f"Could not read annotation CSV: {exc}") from exc
    required = {"image_path", "patient_id", *config.classes}
    if missing := required - columns: raise HTTPException(422, f"Annotation CSV is missing columns: {', '.join(sorted(missing))}")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    run_dir = ROOT_DIR / "artifacts" / "training-runs" / run_id
    command = [sys.executable, "-u", "-m", "app.training.train", "--csv", str(csv_path), "--image-root", str(image_root),
        "--classes", *config.classes, "--model", config.model, "--output", str(run_dir), "--epochs", str(config.epochs),
        "--batch-size", str(config.batch_size), "--learning-rate", str(config.learning_rate), "--patience", str(config.patience),
        "--uncertain-policy", config.uncertain_policy, "--image-size", str(config.image_size)]
    if config.pretrained: command.append("--pretrained")
    if config.horizontal_flip: command.append("--horizontal-flip")
    if config.loss != "bce": command.extend(["--loss", config.loss])
    task = asyncio.create_task(_run_training(request, command, run_dir, run_id))
    state.training_task = task
    state.training_status = {"state":"running", "job_id":run_id, "epoch":0, "total_epochs":config.epochs, "logs":[]}
    return {"job_id":run_id, "status":"running", "message":"Training started. Poll GET /training-status."}


@router.post("/training/stop")
async def stop_training(request: Request, x_training_token: str | None = Header(default=None)):
    _training_auth(x_training_token)
    state = request.app.state
    process = getattr(state, "training_process", None)
    if state.training_status.get("state") != "running" or process is None or process.returncode is not None:
        raise HTTPException(409, "No active training process to stop.")
    process.terminate()
    state.training_status["state"] = "stopping"
    return {"status":"stopping", "message":"Training process termination requested."}


@router.get("/evaluation/plots/{filename}")
def evaluation_plot(filename: str, request: Request):
    if Path(filename).name != filename or not re.fullmatch(r"(?:training_history|(?:roc|pr|cm)_\d+)\.png", filename):
        raise HTTPException(404, "Evaluation plot not found.")
    metrics_path = getattr(request.app.state, "evaluation_path", settings.metrics_path)
    path = metrics_path.parent / filename if filename == "training_history.png" else metrics_path.parent / "plots" / filename
    if not path.is_file(): raise HTTPException(404, "Evaluation plot not found.")
    return Response(path.read_bytes(), media_type="image/png")
