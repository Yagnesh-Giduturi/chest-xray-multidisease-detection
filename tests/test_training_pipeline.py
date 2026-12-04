"""Synthetic software-only smoke test for trainer orchestration, not medical model performance."""
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from app.training.trainer import train_model


class TinySyntheticLabels(Dataset):
    def __init__(self, labels):
        self.frame=pd.DataFrame({"A":[row[0] for row in labels],"B":[row[1] for row in labels]})
        self.labels=labels; self.size=16; self.uncertain_policy="mask"
    def __len__(self): return len(self.labels)
    def __getitem__(self,index):
        y=torch.tensor(self.labels[index],dtype=torch.float32)
        # Deterministic software fixture only; it contains no medical image or clinical claim.
        x=torch.full((3,16,16),float(index%2),dtype=torch.float32)
        return x,y,torch.ones_like(y)


def test_trainer_writes_checkpoint_metrics_and_graphs(tmp_path):
    train=TinySyntheticLabels([[0,1],[1,0],[0,0],[1,1],[0,1],[1,0]])
    val=TinySyntheticLabels([[0,1],[1,0],[0,0],[1,1]])
    test=TinySyntheticLabels([[0,1],[1,0],[0,0],[1,1]])
    loaders=[DataLoader(ds,batch_size=2,shuffle=False) for ds in (train,val,test)]
    model=nn.Sequential(nn.Flatten(),nn.Linear(3*16*16,2))
    history,metrics=train_model(model,*loaders,["A","B"],tmp_path/"checkpoints",
        model_name="synthetic-test-only",epochs=2,lr=1e-2,patience=2,seed=7,device="cpu")
    checkpoint=torch.load(tmp_path/"checkpoints"/"best.pt",map_location="cpu",weights_only=False)
    report=json.loads((tmp_path/"metrics"/"evaluation.json").read_text(encoding="utf-8"))
    assert len(history)>=1 and set(checkpoint["thresholds"])=={"A","B"}
    assert set(report["metrics"])=={"per_class","macro","micro","accuracy_note"}
    assert (tmp_path/"metrics"/"training_history.png").is_file()
    assert (tmp_path/"metrics"/"plots"/"roc_0.png").is_file()
