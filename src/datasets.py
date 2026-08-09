import os, copy, json, math, random, time
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, lfilter
from scipy.stats import chi2, binomtest
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_curve, auc, confusion_matrix,
                             balanced_accuracy_score, matthews_corrcoef)

from .config import *
from .models import TripletLoss, count_params, count_all_params, ImpersonationHead

class RawArrayDataset(Dataset):
    def __init__(self, items):
        self.items = items                       # list[x_arr, y_arr, label]
        self.targets = [it[2] for it in items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        x, y, label = self.items[idx]
        arr = np.stack([x, y], axis=0).astype(np.float32)   # (2, WINDOW_SIZE)
        return torch.from_numpy(arr), label


class TripletDataset(Dataset):
    def __init__(self, items):
        self.base = RawArrayDataset(items)
        self.by_class = {}
        for i, t in enumerate(self.base.targets):
            self.by_class.setdefault(t, []).append(i)

        if len(self.by_class) < 2:
            raise ValueError(
                f'TripletDataset needs >=2 classes for negative sampling; '
                f'found {len(self.by_class)}')

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        a_arr, a_lbl = self.base[idx]
        pos = random.choice([i for i in self.by_class[a_lbl] if i != idx]
                            or [idx])
        n_lbl = random.choice([c for c in self.by_class if c != a_lbl])
        neg = random.choice(self.by_class[n_lbl])
        p_arr, _ = self.base[pos]
        n_arr, _ = self.base[neg]
        return a_arr, p_arr, n_arr, a_lbl


def binary_loaders(name):
    tr = RawArrayDataset(DATA_STORE[name]['train'])
    va = RawArrayDataset(DATA_STORE[name]['val'])
    return (DataLoader(tr, BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=PIN),
            DataLoader(va, BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=PIN))


# training
def _set_backbone_grad(head, flag):
    for p in head.backbone.parameters():
        p.requires_grad = flag

def train_impersonation(backbone):
    print('\n' + '=' * 60 + '\nSTAGE 1 — Impersonation (triplet loss)\n' + '=' * 60)
    head = ImpersonationHead(backbone).to(DEVICE)
    crit = TripletLoss()
    opt  = optim.Adam(head.parameters(), lr=LR)
    sch  = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_IMP)

    tr = DataLoader(TripletDataset(DATA_STORE['impersonation']['train']),
                    BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=PIN)
    va = DataLoader(TripletDataset(DATA_STORE['impersonation']['val']),
                    BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=PIN)
    print(f'  params: {count_params(head):,} | train {len(tr.dataset)} val {len(va.dataset)}')

    hist, best, bad = {'train': [], 'val': []}, math.inf, 0
    for ep in range(1, EPOCHS_IMP + 1):
        head.train(); tot = 0.0
        for a, p, n, _ in tr:
            a, p, n = a.to(DEVICE), p.to(DEVICE), n.to(DEVICE)
            loss = crit(head(a), head(p), head(n))
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        sch.step()
        head.eval(); v = 0.0
        with torch.no_grad():
            for a, p, n, _ in va:
                a, p, n = a.to(DEVICE), p.to(DEVICE), n.to(DEVICE)
                v += crit(head(a), head(p), head(n)).item()
        tl, vl = tot / len(tr), v / max(1, len(va))
        hist['train'].append(tl); hist['val'].append(vl)
        if ep == 1 or ep % 10 == 0:
            print(f'  ep {ep:3d}  train {tl:.4f}  val {vl:.4f}')
        if vl < best:
            best, bad = vl, 0
            torch.save(head.state_dict(), os.path.join(SAVE_DIR, 'stage1.pt'))
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f'  early stop @ {ep}'); break
    json.dump(hist, open(os.path.join(SAVE_DIR, 'stage1_hist.json'), 'w'))
    torch.save(backbone.state_dict(), os.path.join(SAVE_DIR, 'backbone_s1.pt'))
    head.load_state_dict(torch.load(os.path.join(SAVE_DIR, 'stage1.pt'),
                                    map_location=DEVICE))
    return head

def train_replay(backbone, name, HeadClass, epochs, unfreeze_backbone, data_name=None):
    data_name = data_name or name
    print('\n' + '=' * 60 + f'\nSTAGE — {name} (binary)\n' + '=' * 60)

    bb = copy.deepcopy(backbone)
    head = HeadClass(bb).to(DEVICE)

    _set_backbone_grad(head, unfreeze_backbone)
    crit = nn.BCEWithLogitsLoss()
    if unfreeze_backbone:                        
        opt = optim.Adam([
            {'params': head.backbone.parameters(), 'lr': LR * 0.1},
            {'params': head.projector.parameters()}], lr=LR)
    else:                                         # Stage 2: frozen backbone
        opt = optim.Adam(filter(lambda p: p.requires_grad, head.parameters()), lr=LR)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    tr, va = binary_loaders(data_name)
    print(f'  trainable: {count_params(head):,}')

    hist, best, bad = {'train': [], 'val': [], 'acc': []}, math.inf, 0
    for ep in range(1, epochs + 1):
        head.train(); tot = 0.0
        for x, y in tr:
            x, y = x.to(DEVICE), y.float().to(DEVICE)
            loss = crit(head(x), y)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        sch.step()
        head.eval(); v, acc = 0.0, 0.0
        with torch.no_grad():
            for x, y in va:
                x, y = x.to(DEVICE), y.float().to(DEVICE)
                lg = head(x); v += crit(lg, y).item()
                acc += ((torch.sigmoid(lg) > 0.5).long() == y.long()).float().mean().item()
        tl, vl, va_ = tot / len(tr), v / max(1, len(va)), acc / max(1, len(va))
        hist['train'].append(tl); hist['val'].append(vl); hist['acc'].append(va_)
        if ep == 1 or ep % 10 == 0:
            print(f'  ep {ep:3d}  train {tl:.4f}  val {vl:.4f}  acc {va_:.4f}')
        if vl < best:
            best, bad = vl, 0
            torch.save(head.state_dict(), os.path.join(SAVE_DIR, f'{name}.pt'))
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f'  early stop @ {ep}'); break
    json.dump(hist, open(os.path.join(SAVE_DIR, f'{name}_hist.json'), 'w'))
    head.load_state_dict(torch.load(os.path.join(SAVE_DIR, f'{name}.pt'),
                                    map_location=DEVICE))
    return head


def eval_binary(head, name):
    print('\n' + '=' * 60 + f'\n[{name}] binary evaluation\n' + '=' * 60)
    va = RawArrayDataset(DATA_STORE[name]['val'])
    dl = DataLoader(va, BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=PIN)
    ys, ps, probs = [], [], []
    head.eval()
    with torch.no_grad():
        for x, y in dl:
            pr = torch.sigmoid(head(x.to(DEVICE))).cpu().numpy()
            probs.extend(pr); ps.extend((pr > 0.5).astype(int)); ys.extend(np.asarray(y))
    ys, ps, probs = np.array(ys), np.array(ps), np.array(probs)
    fpr, tpr, _ = roc_curve(ys, probs)
    res = {'accuracy': float(accuracy_score(ys, ps)),
           'precision': float(precision_score(ys, ps, zero_division=0)),
           'recall': float(recall_score(ys, ps, zero_division=0)),
           'f1': float(f1_score(ys, ps, zero_division=0)),
           'auc': float(auc(fpr, tpr)),
           'confusion': confusion_matrix(ys, ps).tolist()}
    print(f'  acc {res["accuracy"]*100:.2f}% | P {res["precision"]:.4f} '
          f'| R {res["recall"]:.4f} | F1 {res["f1"]:.4f} | AUC {res["auc"]:.4f}')
    return res


def binary_extra_metrics(head, name):
    va = RawArrayDataset(DATA_STORE[name]['val'])
    dl = DataLoader(va, BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=PIN)
    ys, probs = [], []
    head.eval()
    with torch.no_grad():
        for x, y in dl:
            probs.extend(torch.sigmoid(head(x.to(DEVICE))).cpu().numpy())
            ys.extend(np.asarray(y))
    ys = np.array(ys); probs = np.array(probs)
    # EER from the ROC
    fpr, tpr, thr = roc_curve(ys, probs); fnr = 1 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    eer = float((fpr[idx] + fnr[idx]) / 2); eer_thr = float(thr[idx])
    # PAD metrics at the deployed 0.5 operating point
    preds = (probs > 0.5).astype(int)
    atk = ys == 1; bon = ys == 0
    apcer = float((preds[atk] == 0).mean()) if atk.any() else float('nan')  # attacks passed
    bpcer = float((preds[bon] == 1).mean()) if bon.any() else float('nan')  # genuine rejected
    acer  = float(np.nanmean([apcer, bpcer]))
    spec  = float((preds[bon] == 0).mean()) if bon.any() else float('nan')
    out = {'eer': eer, 'eer_threshold': eer_thr, 'apcer': apcer, 'bpcer': bpcer,
           'acer': acer, 'specificity': spec,
           'balanced_acc': float(balanced_accuracy_score(ys, preds)),
           'mcc': float(matthews_corrcoef(ys, preds))}
    print(f'    EER {eer*100:.2f}% | APCER {apcer*100:.2f}% | BPCER {bpcer*100:.2f}% '
          f'| ACER {acer*100:.2f}% | bAcc {out["balanced_acc"]*100:.2f}% | MCC {out["mcc"]:.3f}')
    return out


def efficiency_report(backbone, rep_head, distance_head):
    print('\n' + '-' * 60 + '\n[Efficiency] on-device cost\n' + '-' * 60)
    def size_mb(m):
        return sum(p.numel() * p.element_size() for p in m.parameters()) / 1e6
    def latency_ms(m, n=50):
        m.eval(); x = torch.randn(1, 2, WINDOW_SIZE, device=DEVICE)
        with torch.no_grad():
            for _ in range(5): m(x)                       # warm-up
            if DEVICE.type == 'cuda': torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(n): m(x)
            if DEVICE.type == 'cuda': torch.cuda.synchronize()
        return 1000.0 * (time.time() - t0) / n
    out = {}
    for tag, m in [('backbone', backbone), ('replay_head', rep_head), ('distance_head', distance_head)]:
        out[tag] = {'params': int(count_all_params(m)), 'size_mb': round(size_mb(m), 3),
                    'latency_ms': round(latency_ms(m), 3)}
        print(f'  {tag:11s}: {out[tag]["params"]:>9,} params | {out[tag]["size_mb"]:.3f} MB '
              f'| {out[tag]["latency_ms"]:.3f} ms/window')
    return out


