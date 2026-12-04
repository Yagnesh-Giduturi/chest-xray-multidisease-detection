"""Inspect a dataset tree and optional canonical annotation CSV."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from PIL import Image
import pandas as pd

IMAGE_EXTENSIONS={".jpg", ".jpeg", ".png", ".dcm", ".dicom"}


def inspect_dataset(image_root, csv_path=None, output=None):
    root=Path(image_root); images=sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    corrupt=[]; hashes={}; duplicates=[]; skipped_dicom_validation=[]
    for path in images:
        try:
            if path.suffix.lower() in {".dcm", ".dicom"}:
                try: import pydicom
                except ImportError:
                    skipped_dicom_validation.append(str(path)); continue
                pydicom.dcmread(path, stop_before_pixels=True)
            else:
                with Image.open(path) as im: im.verify()
        except Exception as exc: corrupt.append({"path":str(path),"error":type(exc).__name__})
        try:
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in hashes: duplicates.append({"path":str(path),"duplicate_of":hashes[digest]})
            else: hashes[digest]=str(path)
        except OSError: pass
    report={"image_root":str(root.resolve()),"images_found":len(images),"by_extension":{},"corrupt_images":corrupt,"exact_duplicates":duplicates,"dicom_validation_skipped_missing_pydicom":skipped_dicom_validation}
    for path in images: report["by_extension"][path.suffix.lower()]=report["by_extension"].get(path.suffix.lower(),0)+1
    if csv_path:
        frame=pd.read_csv(csv_path)
        report["annotation_csv"]={"path":str(Path(csv_path).resolve()),"rows":len(frame),"columns":list(frame.columns),
            "missing_patient_ids":int(frame.get("patient_id",pd.Series(dtype=object)).isna().sum()),
            "unique_patients":int(frame["patient_id"].nunique()) if "patient_id" in frame else None,
            "missing_image_paths":int(frame.get("image_path",pd.Series(dtype=object)).isna().sum())}
        labels=[c for c in frame if c not in {"patient_id","image_path","split"}]
        report["labels"]={c:{"positive":int(pd.to_numeric(frame[c],errors="coerce").eq(1).sum()),
            "negative":int(pd.to_numeric(frame[c],errors="coerce").eq(0).sum()),
            "uncertain":int(pd.to_numeric(frame[c],errors="coerce").eq(-1).sum()),
            "missing":int(frame[c].isna().sum())} for c in labels}
        missing=[]
        for value in frame.get("image_path",[]):
            p=Path(str(value)); p=p if p.is_absolute() else root/p
            if not p.exists(): missing.append(str(value))
        report["missing_paths"] = missing
    if output: Path(output).write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--image-root",required=True)
    parser.add_argument("--csv"); parser.add_argument("--output",default="artifacts/dataset_inspection.json")
    args=parser.parse_args(); print(json.dumps(inspect_dataset(args.image_root,args.csv,args.output),indent=2))

if __name__=="__main__": main()
