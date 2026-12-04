"""CLI: validate/deduplicate a CSV, split by patient, train/evaluate one architecture."""
from __future__ import annotations
import argparse, hashlib, json, random
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import DataLoader
from app.config import DEFAULT_CLASSES, settings
from app.models import build_model
from app.training.dataset import ChestXrayDataset
from app.training.trainer import train_model
from app.preprocessing.image_loader import load_image


def prepare_manifest(csv_path, image_root, classes, output, seed=42, fractions=(.7,.15,.15)):
    frame = pd.read_csv(csv_path)
    required = {"image_path", "patient_id", *classes}
    missing = required - set(frame.columns)
    if missing: raise ValueError(f"CSV missing columns: {sorted(missing)}")
    if frame["patient_id"].isna().any(): raise ValueError("patient_id may not be missing; patient split is required to prevent leakage")
    root = Path(image_root)
    keep, seen = [], set()
    for i, row in frame.iterrows():
        p = Path(str(row.image_path)); p = p if p.is_absolute() else root / p
        if not p.exists(): raise FileNotFoundError(f"Image on row {i+2} does not exist: {p}")
        try: load_image(p)
        except Exception as e: raise ValueError(f"Corrupt or unsupported image on row {i+2}: {p}") from e
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if digest in seen: continue
        seen.add(digest); keep.append(i)
    frame = frame.loc[keep].copy()
    patients = list(frame.patient_id.astype(str).unique()); random.Random(seed).shuffle(patients)
    n = len(patients)
    if n < 3: raise ValueError("At least 3 distinct patients are required for train/validation/test splits")
    n_train = max(1, int(n*fractions[0])); n_val = max(1, int(n*fractions[1]))
    if n_train + n_val >= n: n_train, n_val = n-2, 1
    split = {p: "train" for p in patients[:n_train]}
    split.update({p: "validation" for p in patients[n_train:n_train+n_val]})
    split.update({p: "test" for p in patients[n_train+n_val:]})
    frame["split"] = frame.patient_id.astype(str).map(split)
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    for name in ("train", "validation", "test"):
        frame[frame.split == name].drop(columns="split").to_csv(out/f"{name}.csv", index=False)
    stats = {"images_after_exact_deduplication": len(frame), "unique_patients": n,
             "splits": {s: {"images": int((frame.split == s).sum()), "patients": int(frame.loc[frame.split == s,"patient_id"].nunique())} for s in ("train","validation","test")},
             "positive_counts": {c: int(pd.to_numeric(frame[c], errors="coerce").eq(1).sum()) for c in classes}}
    (out/"dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    counts = [stats["positive_counts"][c] for c in classes]
    fig, ax = plt.subplots(figsize=(max(8, len(classes)*.7), 4)); ax.bar(classes, counts); ax.set_ylabel("Positive annotations")
    ax.set_title("Dataset label distribution (positive rows)"); ax.tick_params(axis="x", rotation=35); fig.tight_layout()
    fig.savefig(out/"class_distribution.png", dpi=140); plt.close(fig)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Optional JSON experiment configuration; explicit CLI flags override it.")
    parser.add_argument("--csv"); parser.add_argument("--image-root")
    parser.add_argument("--classes", nargs="+", default=list(DEFAULT_CLASSES))
    parser.add_argument("--model", choices=["densenet121","resnet50","efficientnet_b0"], default="densenet121")
    parser.add_argument("--output", default="artifacts"); parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16); parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-4); parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--image-size", type=int, default=settings.image_size)
    parser.add_argument("--loss", choices=["bce", "focal"], default="bce")
    parser.add_argument("--pretrained", action="store_true"); parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--uncertain-policy", choices=["mask","negative","positive"], default="mask")
    parser.add_argument("--horizontal-flip", action="store_true", help="Enable only if laterality is irrelevant for the task.")
    pre = argparse.ArgumentParser(add_help=False); pre.add_argument("--config")
    pre_args, _ = pre.parse_known_args()
    if pre_args.config:
        config = json.loads(Path(pre_args.config).read_text(encoding="utf-8"))
        parser.set_defaults(**config)
    args = parser.parse_args()
    if not args.csv or not args.image_root: parser.error("--csv and --image-root are required (or set them in --config)")
    out = Path(args.output); split_dir = out / "splits"
    if (out / "checkpoints" / "best.pt").exists():
        parser.error(f"Checkpoint already exists at {out / 'checkpoints' / 'best.pt'}; choose a new --output directory to preserve it")
    out.mkdir(parents=True, exist_ok=True)
    (out / "training_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    stats = prepare_manifest(args.csv, args.image_root, args.classes, split_dir, args.seed)
    print(json.dumps(stats, indent=2))
    datasets = {s: ChestXrayDataset(split_dir/f"{s}.csv", args.classes, args.image_root, args.image_size,
        train=(s=="train"), uncertain_policy=args.uncertain_policy, horizontal_flip=args.horizontal_flip)
        for s in ("train","validation","test")}
    loaders = {s: DataLoader(d, batch_size=args.batch_size, shuffle=(s=="train"), num_workers=args.workers) for s,d in datasets.items()}
    model = build_model(args.model, len(args.classes), args.pretrained)
    train_model(model, loaders["train"], loaders["validation"], loaders["test"], args.classes,
                out/"checkpoints", args.model, args.epochs, lr=args.learning_rate, patience=args.patience, seed=args.seed, loss_name=args.loss, dataset_info=stats)


if __name__ == "__main__": main()
