"""Compare only real test metrics from completed experiment directories."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def compare(paths, output):
    rows=[]
    for path in paths:
        file=Path(path)
        if file.is_dir(): file=file/"metrics"/"evaluation.json"
        data=json.loads(file.read_text(encoding="utf-8")); metrics=data["metrics"]
        rows.append({"model":data.get("model_name",file.parent.parent.name),"split":data.get("split","unknown"),
            **{f"macro_{k}":v for k,v in metrics.get("macro",{}).items()},
            **{f"micro_{k}":v for k,v in metrics.get("micro",{}).items()}})
    frame=pd.DataFrame(rows); out=Path(output); out.parent.mkdir(parents=True,exist_ok=True); frame.to_csv(out,index=False)
    metrics=[c for c in frame if c.startswith("macro_") and c in {"macro_f1","macro_roc_auc","macro_pr_auc","macro_recall_sensitivity"}]
    if metrics:
        ax=frame.set_index("model")[metrics].plot(kind="bar",figsize=(9,5)); ax.set_ylabel("Measured test metric"); ax.set_title("Model comparison (saved test results)"); ax.figure.tight_layout(); ax.figure.savefig(out.with_suffix(".png"),dpi=140); plt.close(ax.figure)
    return frame

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("runs",nargs="+",help="Experiment folders or evaluation.json files"); p.add_argument("--output",default="artifacts/model_comparison.csv")
    args=p.parse_args(); print(compare(args.runs,args.output).to_string(index=False))

if __name__=="__main__": main()
