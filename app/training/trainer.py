"""Training loop, validation threshold fitting, checkpoint selection, and holdout evaluation."""
from __future__ import annotations
import json, random
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from app.training.losses import masked_bce_with_logits, masked_focal_loss
from app.training.dataset import parse_label
from app.evaluation.metrics import evaluate_arrays
from app.evaluation.plots import save_evaluation_plots
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _collect(model, loader, device):
    model.eval(); probs, targets, known = [], [], []
    with torch.no_grad():
        for images, y, mask in loader:
            logits = model(images.to(device))
            probs.append(logits.sigmoid().cpu().numpy()); targets.append(y.numpy()); known.append(mask.numpy())
    return np.concatenate(probs), np.concatenate(targets), np.concatenate(known)


def fit_thresholds(probs, targets, known, default=0.5):
    thresholds = []
    for j in range(targets.shape[1]):
        mask = known[:, j] > 0
        y = targets[mask, j].astype(int); p = probs[mask, j]
        if len(y) == 0 or len(np.unique(y)) < 2:
            thresholds.append(default); continue
        candidates = np.unique(np.r_[np.linspace(0.05, 0.95, 91), p])
        scores = [2 * ((p >= t) & (y == 1)).sum() / max(1, 2 * ((p >= t) & (y == 1)).sum() + ((p >= t) & (y == 0)).sum() + ((p < t) & (y == 1)).sum()) for t in candidates]
        thresholds.append(float(candidates[int(np.argmax(scores))]))
    return thresholds


def train_model(model, train_loader, val_loader, test_loader, classes, output_dir: str | Path,
                model_name="densenet121", epochs=20, lr=1e-4, patience=5, seed=42, device="auto", loss_name="bce", dataset_info=None):
    """Fit on train, select checkpoint on validation loss, fit thresholds on validation, test once."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device)
    model.to(device)
    # Imbalance weighting is estimated from observed training labels only.
    ds = train_loader.dataset
    weights = []
    for label in classes:
        pairs = [parse_label(v, ds.uncertain_policy) for v in ds.frame[label].tolist()]
        positives = sum(y for y, known in pairs if known)
        negatives = sum(1-y for y, known in pairs if known)
        weights.append(float(negatives / positives) if positives else 1.0)
    pos_weight = torch.tensor(weights, dtype=torch.float32, device=device).clamp(min=0.25, max=20.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.5)
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    best_loss, stale, history = float("inf"), 0, []
    for epoch in range(epochs):
        model.train(); losses=[]
        for x, y, known in train_loader:
            x, y, known = x.to(device), y.to(device), known.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss_fn = masked_focal_loss if loss_name == "focal" else masked_bce_with_logits
            loss = loss_fn(model(x), y, known, pos_weight)
            loss.backward(); optimizer.step(); losses.append(loss.item())
        val_p, val_y, val_k = _collect(model, val_loader, device)
        val_loss = _masked_bce_numpy(val_p, val_y, val_k)
        scheduler.step(val_loss)
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "val_loss": val_loss})
        print(f"epoch {epoch+1}/{epochs}: train_loss={np.mean(losses):.4f} val_loss={val_loss:.4f}")
        if val_loss < best_loss:
            best_loss, stale = val_loss, 0
            torch.save({"state_dict": model.state_dict(), "model_name": model_name, "classes": classes,
                        "image_size": train_loader.dataset.size, "model_version": f"1.0-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
                        "training_info": {"epochs": epoch + 1, "best_val_loss": val_loss, "seed": seed,
                                          "loss": loss_name, "pos_weight": weights,
                                          "dataset_summary": dataset_info or {},
                                          "checkpoint_selection": "lowest validation masked BCE"}}, output_dir / "best.pt")
        else:
            stale += 1
            if stale >= patience: break
    checkpoint = torch.load(output_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    vp, vy, vk = _collect(model, val_loader, device)
    thresholds = fit_thresholds(vp, vy, vk)
    checkpoint["thresholds"] = dict(zip(classes, thresholds))
    checkpoint["training_info"]["threshold_method"] = "per-class maximum F1 on validation probabilities"
    torch.save(checkpoint, output_dir / "best.pt")
    # Test split is evaluated exactly once after checkpoint and thresholds are fixed.
    tp, ty, tk = _collect(model, test_loader, device)
    metrics = evaluate_arrays(ty, tp, tk, thresholds, classes)
    (output_dir.parent / "metrics").mkdir(parents=True, exist_ok=True)
    (output_dir.parent / "metrics" / "evaluation.json").write_text(json.dumps({"metrics": metrics, "training_history": history,
        "thresholds": dict(zip(classes, thresholds)), "model_name": model_name, "split": "patient-level test holdout"}, indent=2), encoding="utf-8")
    save_evaluation_plots(ty, tp, tk, classes, thresholds, output_dir.parent / "metrics" / "plots")
    fig, ax = plt.subplots(); ax.plot([h["epoch"] for h in history], [h["train_loss"] for h in history], label="Train")
    ax.plot([h["epoch"] for h in history], [h["val_loss"] for h in history], label="Validation")
    ax.set(xlabel="Epoch", ylabel="Masked BCE loss", title="Training history"); ax.legend(); fig.tight_layout()
    fig.savefig(output_dir.parent / "metrics" / "training_history.png", dpi=140); plt.close(fig)
    return history, metrics


def _masked_bce_numpy(p, y, known):
    eps = 1e-7
    p = np.clip(p, eps, 1-eps)
    losses = -(y*np.log(p) + (1-y)*np.log(1-p)) * known
    return float(losses.sum() / max(1, known.sum()))
