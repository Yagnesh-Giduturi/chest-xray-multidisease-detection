"""Per-class multilabel evaluation that masks unobserved labels."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, average_precision_score)


def evaluate_arrays(targets, probabilities, known, thresholds, classes):
    per_class = {}
    yt_all, yp_all = [], []
    for i, label in enumerate(classes):
        mask = np.asarray(known)[:, i] > 0
        y = np.asarray(targets)[mask, i].astype(int)
        p = np.asarray(probabilities)[mask, i]
        pred = (p >= thresholds[i]).astype(int)
        cm = confusion_matrix(y, pred, labels=[0,1]) if len(y) else np.zeros((2,2), dtype=int)
        tn, fp, fn, tp = cm.ravel()
        rng = np.random.default_rng(42 + i)
        bootstrap = {"recall_sensitivity": [], "specificity": [], "f1": []}
        if len(y) >= 2:
            for _ in range(300):
                indices = rng.integers(0, len(y), size=len(y))
                by, bp = y[indices], pred[indices]
                btp = int(((by == 1) & (bp == 1)).sum()); bfn = int(((by == 1) & (bp == 0)).sum())
                btn = int(((by == 0) & (bp == 0)).sum()); bfp = int(((by == 0) & (bp == 1)).sum())
                if btp + bfn: bootstrap["recall_sensitivity"].append(btp/(btp+bfn))
                if btn + bfp: bootstrap["specificity"].append(btn/(btn+bfp))
                denom = 2*btp + bfp + bfn
                if denom: bootstrap["f1"].append(2*btp/denom)
        confidence_intervals = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None for k,v in bootstrap.items()}
        per_class[label] = {
            "support": int(len(y)), "positive_support": int(y.sum()),
            "accuracy": float(accuracy_score(y,pred)) if len(y) else None,
            "precision": float(precision_score(y,pred,zero_division=0)) if len(y) else None,
            "recall_sensitivity": float(recall_score(y,pred,zero_division=0)) if len(y) else None,
            "specificity": float(tn/(tn+fp)) if tn+fp else None,
            "f1": float(f1_score(y,pred,zero_division=0)) if len(y) else None,
            "false_positive_rate": float(fp/(fp+tn)) if fp+tn else None,
            "false_negative_rate": float(fn/(fn+tp)) if fn+tp else None,
            "roc_auc": float(roc_auc_score(y,p)) if len(np.unique(y)) == 2 else None,
            "pr_auc": float(average_precision_score(y,p)) if len(np.unique(y)) == 2 else None,
            "confusion_matrix": cm.tolist(),
            "bootstrap_95_percent_ci": confidence_intervals,
        }
        yt_all.extend(y.tolist()); yp_all.extend(pred.tolist())
    valid = [v for v in per_class.values() if v["support"]]
    macro = {metric: float(np.mean([v[metric] for v in valid if v[metric] is not None])) if any(v[metric] is not None for v in valid) else None
             for metric in ("accuracy","precision","recall_sensitivity","specificity","f1","roc_auc","pr_auc")}
    flat_y, flat_pred = [], []
    for i in range(len(classes)):
        m = np.asarray(known)[:,i] > 0
        flat_y.extend(np.asarray(targets)[m,i].astype(int)); flat_pred.extend((np.asarray(probabilities)[m,i] >= thresholds[i]).astype(int))
    micro = {"accuracy": float(accuracy_score(flat_y,flat_pred)) if flat_y else None,
             "precision": float(precision_score(flat_y,flat_pred,zero_division=0)) if flat_y else None,
             "recall_sensitivity": float(recall_score(flat_y,flat_pred,zero_division=0)) if flat_y else None,
             "f1": float(f1_score(flat_y,flat_pred,zero_division=0)) if flat_y else None}
    return {"per_class": per_class, "macro": macro, "micro": micro,
            "accuracy_note": "Label-wise threshold accuracy; can be misleading with class imbalance and is not a stand-alone measure of clinical performance."}
