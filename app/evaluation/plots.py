"""Generate evaluation figures from held-out predictions, never from synthetic metrics."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve


def save_evaluation_plots(targets, probs, known, classes, thresholds, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    for j, name in enumerate(classes):
        mask = np.asarray(known)[:,j] > 0; y = np.asarray(targets)[mask,j].astype(int); p = np.asarray(probs)[mask,j]
        if len(np.unique(y)) < 2: continue
        fpr,tpr,_ = roc_curve(y,p); precision,recall,_ = precision_recall_curve(y,p)
        fig,ax=plt.subplots(); ax.plot(fpr,tpr); ax.plot([0,1],[0,1],"--",color="gray"); ax.set(xlabel="False positive rate",ylabel="Sensitivity",title=f"ROC: {name}"); fig.tight_layout(); fig.savefig(out/f"roc_{j}.png",dpi=140); plt.close(fig)
        fig,ax=plt.subplots(); ax.plot(recall,precision); ax.set(xlabel="Recall",ylabel="Precision",title=f"Precision-recall: {name}"); fig.tight_layout(); fig.savefig(out/f"pr_{j}.png",dpi=140); plt.close(fig)
        pred=p>=thresholds[j]
        cm=np.array([[( (y==0)&(~pred)).sum(),((y==0)&pred).sum()], [((y==1)&(~pred)).sum(),((y==1)&pred).sum()]])
        fig,ax=plt.subplots(); ax.imshow(cm,cmap="Blues"); ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Negative","Positive"],yticklabels=["Negative","Positive"],xlabel="Predicted",ylabel="Observed",title=f"Confusion matrix: {name}")
        for (r,c),v in np.ndenumerate(cm): ax.text(c,r,str(v),ha="center",va="center")
        fig.tight_layout(); fig.savefig(out/f"cm_{j}.png",dpi=140); plt.close(fig)
