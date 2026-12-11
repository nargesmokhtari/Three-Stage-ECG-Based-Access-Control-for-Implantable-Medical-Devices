import numpy as np
import torch
from .config import ACIMD_WHT_LEN, ACIMD_ALPHA, BATCH_SIZE, DEVICE, SEED, WINDOW_SIZE
from .stage3_distance import _copresent_window, _distance_window
from .preprocessing import _windows
from sklearn.metrics import roc_curve, auc

def _fwht(a):
    a = np.asarray(a, dtype=np.float64).copy()
    n = len(a); h = 1
    while h < n:
        a = a.reshape(n // (2 * h), 2, h)
        u, v = a[:, 0, :], a[:, 1, :]
        a = np.stack([u + v, u - v], axis=1).reshape(n)
        h *= 2
    return a / np.sqrt(n)

def acimd_similarity(x_win, y_win):
    L = ACIMD_WHT_LEN
    def prep(s):
        s = np.asarray(s, dtype=np.float64)
        s = s[:L] if len(s) >= L else np.pad(s, (0, L - len(s)))
        s = (s - s.mean()) / (s.std() + 1e-8)
        return _fwht(s)
    cx, cy = prep(x_win), prep(y_win)
    if cx.std() < 1e-12 or cy.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(cx, cy)[0, 1])

def _acimd_best_threshold(scores, labels):
    scores = np.asarray(scores, float); labels = np.asarray(labels, int)
    if len(np.unique(labels)) < 2:
        return ACIMD_ALPHA
    cands = np.unique(scores)
    best_a, best_acc = ACIMD_ALPHA, -1.0
    for a in cands:
        pred = (scores < a).astype(int)
        acc = float((pred == labels).mean())
        if acc > best_acc:
            best_acc, best_a = acc, float(a)
    return best_a

@torch.no_grad()
def proximity_scores(head,users,seed):
    rng=np.random.default_rng(seed)
    head.eval()
    groups={k:[] for k in ('genuine','xsub','stale','corr','noise')}
    for u in users:
        for start in _windows(u):
            x=u['x_lead'][start:start+WINDOW_SIZE]
            pairs={'genuine':_copresent_window(u,start,rng),
                   **{k:_distance_window(u,start,k,rng,all_users=users) for k in ('xsub','stale','corr')},
                   'noise':(x,rng.normal(0,np.std(x)+1e-8,len(x)))}
            for k,p in pairs.items():
                if p is not None:
                    groups[k].append(p)
    out={}
    for k,pairs in groups.items():
        if not pairs:
            raise ValueError(f'No proximity trials: {k}')
        cnn=[]
        for i in range(0,len(pairs),BATCH_SIZE):
            batch=np.asarray(pairs[i:i+BATCH_SIZE],dtype=np.float32)
            cnn.extend(torch.sigmoid(head(torch.from_numpy(batch).to(DEVICE))).cpu().tolist())
        baseline=np.asarray([abs(acimd_similarity(*p)) for p in pairs])
        pearson=np.asarray([abs(float(np.corrcoef(*p)[0,1])) if min(np.std(p[0]),np.std(p[1]))>1e-12 else 0. for p in pairs])
        out[k]=(np.asarray(cnn),baseline,pearson)
    return out


def proximity_comparison(head,val_users,test_users,threshold):
    v=proximity_scores(head,val_users,SEED+71)
    t=proximity_scores(head,test_users,SEED+72)
    labels=np.concatenate([np.full(len(a[0]),int(k!='genuine')) for k,a in v.items()])
    alpha=_acimd_best_threshold(np.concatenate([a[1] for a in v.values()]),labels)
    hybrid_alpha=_acimd_best_threshold(np.concatenate([a[2] for a in v.values()]),labels)
    rows=[]
    for k,(cnn,base,corr) in t.items():
        genuine=k=='genuine'
        correct=lambda p: float(np.mean(p == (not genuine)))
        rows.append(dict(scenario=k,n=len(cnn),acimd=correct(base<alpha),
                         cnn=correct(cnn>=threshold),hybrid=correct((cnn>=threshold)|(corr<hybrid_alpha))))
    return dict(acimd_threshold=alpha,cnn_threshold=threshold,hybrid_correlation_threshold=hybrid_alpha,rows=rows)
