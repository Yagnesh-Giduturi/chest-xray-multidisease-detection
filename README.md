# AI-Powered Chest X-ray Multi-Disease Research Application

An end-to-end research application for patient-level dataset preparation, masked multi-label training, held-out evaluation, checkpoint-backed inference, Grad-CAM, a FastAPI API, and a Streamlit dashboard.

> **Medical disclaimer:** This is research and educational software, not a clinically validated medical device. It does not provide diagnoses or replace a qualified clinician. Grad-CAM visualizes model sensitivity; highlighted regions are not proof of disease. Do not use outputs for clinical decisions.

## Current workspace status

This checkout starts without a dataset or trained checkpoint. The application therefore returns no invented predictions or performance metrics: `/predict` and `/explain` return HTTP 503 until a real model is trained and installed. `/evaluation` reports that test results are unavailable. A readable image check is not a chest X-ray modality classifier; this project does not claim it can confirm uploaded content is a suitable chest X-ray.

## Architecture

The full project workflow and report are available in [the project documentation PDF](docs/Chest_XRay_AI_Project_Report.pdf).

```text
CSV annotations + local images
        │
        ├── canonical label mapping (unknowns remain unknown)
        ├── integrity checks, exact duplicate removal, patient-level split
        └── train / validation / test manifests
                    │
       DenseNet121 / ResNet50 / EfficientNet-B0
                    │
       validation checkpoint choice + per-label thresholds
                    │
       independent test evaluation and saved plots
                    │
        FastAPI inference + Grad-CAM ── Streamlit dashboard
```

Important modules:

- `app/preprocessing/`: shared grayscale decode, aspect-preserving 224-pixel preprocessing, conservative augmentation.
- `app/training/`: annotation mapping, unknown-label masking, patient-level split, class weighting, training and checkpoint selection.
- `app/evaluation/`: per-class and macro/micro metrics, confusion matrices, ROC and precision-recall plots.
- `scripts/inspect_dataset.py` and `scripts/compare_models.py`: dataset inventory and measured architecture comparison.
- `app/explainability/`: Grad-CAM for supported torchvision CNN architectures.
- `app/api/`: FastAPI prediction, explanation, health, model information, evaluation and label routes.
- `scripts/`: dataset inspection, held-out evaluation, and architecture comparison utilities.
- `frontend/streamlit_app.py`: dashboard and downloadable JSON report/heatmaps.

## Requirements and Windows setup

Python 3.11 is recommended. PyTorch and torchvision must be compatible versions. The current checkout's base environment has PyTorch but no torchvision; installing the project requirements adds it. For NVIDIA GPU support, install the PyTorch build matching your CUDA driver using the official PyTorch install selector, then install the remaining requirements.

In PowerShell from the project directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

If PowerShell blocks venv activation, either run `Set-ExecutionPolicy -Scope Process Bypass` for that terminal, or call `.\.venv\Scripts\python.exe` directly. DICOM support is provided by `pydicom`; raster JPG/JPEG/PNG decoding uses Pillow.

## Dataset access and preparation

Use only data you are authorized to process. NIH ChestX-ray14, CheXpert, and MIMIC-CXR each have their own citation, access, and license requirements. MIMIC-CXR access requires the official credentialing and data-use process. Obtain datasets through their official distribution channels; do not share restricted data or attempt to bypass access controls. This repository includes no patient images.

The required CSV columns are:

| Column | Meaning |
| --- | --- |
| `image_path` | Image path, relative to `--image-root`, or absolute path |
| `patient_id` | Stable patient identifier used to prevent split leakage |
| one column per class | `1` positive, `0` known negative, blank unknown; `-1`/`uncertain` follows the uncertainty policy |

Start with `datasets/sample/annotations_template.csv`. The model classes must match the real dataset labels. Do not use the default example classes if those labels are not present or justified in your dataset. For example, prepare a mapping file based on the source annotation's actual column names:

```json
{
  "Pneumonia": "source_pneumonia_column",
  "Pleural Effusion": ["source_effusion_column", "source_pleural_fluid_column"]
}
```

Then map source columns into canonical columns (replace names with real source labels):

```powershell
python -m app.training.map_annotations --input datasets\source.csv --output datasets\canonical.csv --mapping datasets\sample\label_mapping.example.json
```

When mapping multiple source columns into one target, any known positive maps to positive, all-known-negative maps to negative, and otherwise the result stays unknown. Review this rule for the semantics of your dataset before using it. Never silently convert missing findings to negative.

Training preparation checks required fields, missing patient identifiers, image readability and exact file duplicates, then creates deterministic patient-level train/validation/test CSV files. Near-duplicate detection is not implemented; exact byte duplicates are removed. Inspect `dataset_stats.json` and the class-distribution plot before training. For small datasets, the random patient split may not provide adequate class coverage; adjust the data/split strategy and document it before interpreting results.

Inspect an image tree and annotation CSV before training:

```powershell
python -m scripts.inspect_dataset --image-root datasets\images --csv datasets\canonical.csv --output artifacts\dataset_inspection.json
```

## Train a model

The training CLI trains one architecture per run. Select only labels available in the manifest. Example for a dataset with two actual labels:

```powershell
python -m app.training.train `
  --csv datasets\canonical.csv `
  --image-root datasets\images `
  --classes Pneumonia "Pleural Effusion" `
  --model densenet121 `
  --output artifacts\densenet121 `
  --epochs 20 `
  --batch-size 16 `
  --pretrained
```

Or edit `configs/experiment.example.json` and pass `--config configs\experiment.example.json`. Explicit CLI options override config-file values. BCE is the default objective; focal loss is optional with `--loss focal`.

Architectures can be compared with separate runs using `--model densenet121`, `--model resnet50`, and `--model efficientnet_b0`, each with its own `--output` folder. Compare the resulting test-set `evaluation.json` files. Checkpoint selection uses validation loss; thresholds are fitted per class using validation F1. The independent test set is evaluated after those choices are fixed. The default uncertain-label policy is `mask`; use `--uncertain-policy negative` or `positive` only when justified and report that choice. Class weighting is computed only from observed training labels and clipped for stability. Horizontal flips are off by default; enable only when laterality is irrelevant to the task.

To compare a different set of labels or resize, pass the appropriate `--classes`; change `IMAGE_SIZE` in `.env` or set it in the shell before launching training. Pretrained weight downloads occur only if `--pretrained` is used, subject to torchvision availability and network access.

Compare completed runs (this reads saved test results and does not retrain):

```powershell
python -m scripts.compare_models artifacts\densenet121 artifacts\resnet50 artifacts\efficientnet_b0 --output artifacts\model_comparison.csv
```

Artifacts from an output directory include:

- `checkpoints/best.pt`: selected model and validation-derived thresholds.
- `metrics/evaluation.json`: real held-out test metrics or no file if training did not complete.
- `metrics/plots/`: per-class confusion matrices, ROC and precision-recall curves (only where the test labels support those curves).
- `metrics/training_history.png`: training and validation loss.
- `splits/`: patient-level CSV manifests, dataset statistics and label distribution figure.

## Evaluation

The evaluation code reports per-class accuracy, precision, sensitivity/recall, specificity, false positive/negative rates, F1, ROC-AUC, PR-AUC/average precision, support, confusion matrices, and deterministic bootstrap intervals for sensitivity, specificity, and F1 where practical. Macro and micro summaries are included where defined. Unknown targets are masked. AUC is `null` when the test set lacks either class. Accuracy can look high under imbalance and is not a stand-alone measure of model quality. False negatives and per-class sensitivity deserve particular review. Never use validation metrics as test performance.

## Start the API and frontend

From the project directory, activate `.venv` first. In PowerShell window 1:

```powershell
$env:MODEL_CHECKPOINT = "artifacts/densenet121/checkpoints/best.pt"
$env:EVALUATION_FILE = "artifacts/densenet121/metrics/evaluation.json"
uvicorn app.main:app --reload
```

In PowerShell window 2:

```powershell
$env:API_BASE_URL = "http://127.0.0.1:8000"
streamlit run frontend\streamlit_app.py
```

Open the Streamlit URL printed in the terminal. The API Swagger UI is at `http://127.0.0.1:8000/docs`. Routes include `POST /predict`, `POST /explain?disease=...`, `GET /health`, `GET /model-info`, `GET /evaluation`, `GET /supported-classes`, `GET /training-status`, `POST /training/start`, and `POST /training/stop`. The upload cap defaults to 20 MB (`MAX_UPLOAD_BYTES`); request middleware rejects oversized bodies before multipart parsing. FastAPI handles upload parts through its managed spooled-file mechanism and closes them with the request. DICOM is optional.

Training endpoints accept annotation and image paths only inside this repository's `datasets` directory. They use fixed training code and bounded parameters, and write into a unique run folder. If `TRAINING_API_TOKEN` is set, requests require that value in `X-Training-Token`; set the same variable for Streamlit. Keep the service on localhost or add suitable access controls before exposing it on a network.

`/predict` checks file type, decode, and minimum raster dimensions. It cannot confirm the modality is a chest radiograph, orientation, view, or patient identity. Do not send identifiable information to an exposed network service. Add authentication, access controls, retention policy, and infrastructure protections before deployment beyond a local research environment.

## Docker

With Docker Desktop installed:

```powershell
docker compose up --build
```

Then open `http://localhost:8501` and `http://localhost:8000/docs`. Place a trained checkpoint under `artifacts/checkpoints/best.pt` and evaluation metrics under `artifacts/metrics/evaluation.json`, or adjust the Compose environment. The default image is CPU-oriented; GPU container configuration is environment-specific.

## Tests

```powershell
python -m pytest -q
```

Tests cover image validation/preprocessing including blank and oversized files, unknown labels, dataset loading, masked loss, threshold fitting, metrics, patient-level splitting/exact deduplication, missing checkpoints, synthetic Grad-CAM behavior, trainer artifact creation with software-only fixtures, and untrained API routes. DICOM decode requires pydicom; CNN construction requires compatible torchvision.

## Limitations and troubleshooting

- No dataset or trained weights are included. The default app correctly refuses inference until a checkpoint containing `state_dict`, `classes`, architecture metadata, and thresholds is installed.
- A CNN classifier can return domain-specific correlations. This code does not establish clinical validity, calibration across populations, robustness, or safe use.
- This is multi-label classification. There is no softmax; each class has an independent sigmoid score and threshold.
- Model architecture support depends on compatible PyTorch/torchvision. If import fails, reinstall a matching pair using the official PyTorch installation instructions.
- This development environment has CPU PyTorch 2.10.0, no torchvision, no pydicom, and no GPU. Installing the missing packages was attempted but blocked because DNS/network access to the package index is unavailable. Real architecture construction/training and real DICOM decoding therefore could not run here.
- `ModuleNotFoundError` during launch usually means the virtual environment is not activated or requirements were not installed.
- If all predictions are unavailable, check `MODEL_CHECKPOINT`, checkpoint class metadata, and server logs. If the API returns 503, it has no usable trained checkpoint.
- If `ROC-AUC`/`PR-AUC` are absent for a class, the patient-level test set may not contain both positive and negative examples.
- Patient IDs must be stable and nonempty. Duplicate image bytes are removed; near duplicates across patient IDs require additional dataset-specific review.
- The default training augmentation uses slight rotations/translations and modest brightness/contrast changes. Horizontal flips require an explicit opt-in and may be inappropriate for laterality-sensitive tasks.

## License and citations

This repository is research software. Dataset terms govern the images and labels; follow each dataset's citation and license requirements. Add your own software license and study-specific model card before redistributing trained weights or results.
