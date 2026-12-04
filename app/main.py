"""FastAPI application entry point."""
from contextlib import asynccontextmanager
import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import router
from app.config import settings
from app.inference.predictor import Predictor
from app.utils.logging import configure_logging
from app.utils.middleware import UploadSizeLimitMiddleware

configure_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.evaluation_path = settings.metrics_path
    app.state.training_status = {"state": "idle", "epoch": 0, "total_epochs": 0, "logs": []}
    app.state.training_process = None
    app.state.training_task = None
    try:
        app.state.predictor = Predictor(settings.checkpoint_path, settings.device)
        logger.info("Model loaded: available=%s", app.state.predictor.available)
    except Exception:
        logger.exception("Checkpoint could not be loaded; starting without inference")
        app.state.predictor = Predictor(checkpoint_path=settings.checkpoint_path.with_name("missing.pt"), device=settings.device)
    yield


app = FastAPI(title="Chest X-ray Multi-Disease Research API", version="1.0.0",
              description="Research and educational screening only; not a diagnostic device.", lifespan=lifespan)
app.add_middleware(UploadSizeLimitMiddleware, max_upload_bytes=settings.max_upload_bytes)
if settings.cors_origins:
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_credentials=False,
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type", "X-Training-Token"])
app.include_router(router)
