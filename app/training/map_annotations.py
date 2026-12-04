"""Map source annotation columns to canonical classes without turning unknowns negative."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
from app.training.dataset import parse_label


def map_annotations(input_csv, output_csv, mapping_json):
    """mapping JSON is {canonical_label: source_column_or_list_of_columns}.

    For merged labels, a known positive wins, all-known-negative becomes negative,
    and any remaining unresolved combination stays unknown.
    """
    frame = pd.read_csv(input_csv)
    mapping = json.loads(Path(mapping_json).read_text(encoding="utf-8"))
    for required in ("image_path", "patient_id"):
        if required not in frame: raise ValueError(f"Source annotations must include {required!r}")
    out = frame[["image_path", "patient_id"]].copy()
    for target, sources in mapping.items():
        sources = [sources] if isinstance(sources, str) else sources
        missing = set(sources) - set(frame.columns)
        if missing: raise ValueError(f"Mapping for {target} references missing source columns: {sorted(missing)}")
        mapped=[]
        for _, row in frame[sources].iterrows():
            parsed = [parse_label(value, "mask") for value in row.tolist()]
            if any(known and label == 1 for label,known in parsed): mapped.append(1)
            elif all(known and label == 0 for label,known in parsed): mapped.append(0)
            else: mapped.append("")
        out[target]=mapped
    out.to_csv(output_csv,index=False)
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",required=True); parser.add_argument("--output",required=True); parser.add_argument("--mapping",required=True)
    args=parser.parse_args(); result=map_annotations(args.input,args.output,args.mapping)
    print(f"Wrote {len(result)} rows and {len(result.columns)-2} canonical labels to {args.output}")


if __name__=="__main__": main()
