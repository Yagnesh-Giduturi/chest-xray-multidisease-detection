"""Evaluate an existing checkpoint on a previously reserved patient-level test CSV."""
import argparse, json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from app.inference.predictor import Predictor
from app.training.dataset import ChestXrayDataset
from app.training.trainer import _collect
from app.evaluation.metrics import evaluate_arrays
from app.evaluation.plots import save_evaluation_plots

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--checkpoint",required=True); p.add_argument("--csv",required=True); p.add_argument("--image-root",required=True); p.add_argument("--output",default="artifacts/metrics/evaluation.json"); p.add_argument("--batch-size",type=int,default=16)
    a=p.parse_args(); predictor=Predictor(Path(a.checkpoint)); meta=predictor.metadata
    ds=ChestXrayDataset(a.csv,meta["classes"],a.image_root,int(meta.get("image_size",224)),train=False)
    probs,targets,known=_collect(predictor.model,DataLoader(ds,batch_size=a.batch_size),predictor.device)
    thresholds=[meta.get("thresholds",{}).get(c,.5) for c in meta["classes"]]
    report={"metrics":evaluate_arrays(targets,probs,known,thresholds,meta["classes"]),"model_name":meta["model_name"],"split":"user-supplied test set; caller must ensure it was held out"}
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(report,indent=2),encoding="utf-8")
    save_evaluation_plots(targets,probs,known,meta["classes"],thresholds,out.parent/"plots")
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
