# Dataset preparation

Place de-identified images in a local directory and create a CSV with `image_path`, `patient_id`, and one column per label. `image_path` is relative to the `--image-root` directory unless absolute. Use `1` for positive, `0` for explicitly negative, and blank for unknown. `-1` or `uncertain` is treated according to `--uncertain-policy` (default `mask`). Never convert absent labels into negatives without a justified dataset-specific policy.

See `sample/annotations_template.csv`. Configure `--classes` to the labels actually supported by the selected dataset. NIH ChestX-ray14, CheXpert, and MIMIC-CXR have different label vocabularies, uncertain-label conventions, access controls, and license terms; map them deliberately and only after meeting their terms. MIMIC-CXR and other restricted sources require their official registration/training/credential process. This project does not fetch gated data or contain example clinical images.
