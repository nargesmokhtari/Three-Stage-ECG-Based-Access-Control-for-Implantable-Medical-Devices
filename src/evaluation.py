import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, auc, accuracy_score, f1_score, confusion_matrix
from .config import DATA_STORE, BATCH_SIZE, DEVICE, SEED
from .datasets import RawArrayDataset
from .stage1_impersonation import _balanced_pairs

def collect_identity_scores(head, split):
    ds = RawArrayDataset(DATA_STORE['impersonation'][split])
    dl = DataLoader(ds, BATCH_SIZE, shuffle=False)
    by_class = {}
    head.eval()
    with torch.no_grad():
        for x, labels in dl:
            for emb, label in zip(head(x.to(DEVICE)).cpu(), labels.tolist()):
                by_class.setdefault(label, []).append(emb)

    state = random.getstate()
    try:
        random.seed(SEED + (1 if split == 'val' else 2))
        genuine, impostor = _balanced_pairs(by_class)
    finally:
        random.setstate(state)
    return np.array([1]*len(genuine) + [0]*len(impostor)), -np.array(genuine + impostor)


def collect_binary_scores(head, name, split):
    dl = DataLoader(RawArrayDataset(DATA_STORE[name][split]), BATCH_SIZE, shuffle=False)
    labels, scores = [], []
    head.eval()
    with torch.no_grad():
        for x, y in dl:
            labels.extend(y.tolist()); scores.extend(torch.sigmoid(head(x.to(DEVICE))).cpu().tolist())
    return np.asarray(labels), np.asarray(scores)


def roc_summary(y, scores):
    if len(np.unique(y)) != 2 or not np.isfinite(scores).all():
        raise ValueError("Evaluation requires both classes and finite scores.")
    fpr, tpr, thr = roc_curve(y, scores)
    thr = np.where(np.isfinite(thr), thr, np.nextafter(float(np.max(scores)), np.inf))
    idx = np.argmin(np.abs(fpr - (1-tpr)))
    return {'auc': float(auc(fpr, tpr)), 'eer': float((fpr[idx]+1-tpr[idx])/2), 'eer_threshold': float(thr[idx])}


def report_at_threshold(y, scores, threshold):
    pred = (scores >= threshold).astype(int)
    report = roc_summary(y, scores)
    report.pop('eer_threshold')
    report.update(accuracy=float(accuracy_score(y, pred)), f1=float(f1_score(y, pred, zero_division=0)),
                  threshold_from_validation=float(threshold), confusion=confusion_matrix(y, pred).tolist())
    return report
