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
from .datasets import RawArrayDataset, TripletDataset
from .models import count_params, ImpersonationHead
from .preprocessing import _windows

def gen_impersonation(train_u, val_u):
    print('\n[Stage 1] generating raw time-domain windows..')
    half = WINDOW_SIZE // 2         
    out = {}
    for split, group in [('train', train_u), ('val', val_u)]:
        items = []
        class_map = {u['user_id']: i for i, u in enumerate(sorted(group, key=lambda u: u['user_id']))}
        for u in group:
            cls = class_map[u['user_id']]
            centred = 0
            sig_len = min(len(u['x_lead']), len(u['y_lead']))
            for rp in u['r_peaks']:
                s, e = rp - half, rp + half
                if s < 0 or e > sig_len:
                    continue
                items.append((u['x_lead'][s:e].astype(np.float32),
                              u['y_lead'][s:e].astype(np.float32), cls))
                centred += 1
                if centred >= MAX_WIN_USER:
                    break
            if centred < 10:                                              
                for s in _windows(u):
                    items.append((u['x_lead'][s:s + WINDOW_SIZE].astype(np.float32),
                                  u['y_lead'][s:s + WINDOW_SIZE].astype(np.float32), cls))
        out[split] = items
        print(f'  {split}: {len(items)} windows ({len(group)} users)')
    DATA_STORE['impersonation'] = out


def _balanced_pairs(class_embs, max_per_class=200):
    genuine = []
    for c in class_embs:
        embs = class_embs[c]
        if len(embs) < 2:                       
            continue
        pairs = [(i, j) for i in range(len(embs))
                 for j in range(i + 1, len(embs))]
        random.shuffle(pairs)
        for i, j in pairs[:max_per_class]:      
            genuine.append(1 - F.cosine_similarity(
                embs[i][None], embs[j][None]).item())
            
    impostor = []
    all_classes = list(class_embs.keys())
    target = len(genuine)
    while len(impostor) < target and len(all_classes) > 1:
        c1, c2 = random.sample(all_classes, 2)
        e1 = random.choice(class_embs[c1]); e2 = random.choice(class_embs[c2])
        impostor.append(1 - F.cosine_similarity(e1[None], e2[None]).item())
    return genuine, impostor

def eval_stage1(head):
    print( '\n[Stage 1] EER / AUC evaluation\n' )
    ds = TripletDataset(DATA_STORE['impersonation']['val'])
    dl = DataLoader(ds, BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=PIN)
    class_embs = {}
    head.eval()
    with torch.no_grad():
        for a, _, _, lbls in dl:
            emb = head(a.to(DEVICE)).cpu()
            for i, l in enumerate(lbls.tolist()):
                class_embs.setdefault(l, []).append(emb[i])

    genuine, impostor = _balanced_pairs(class_embs)
    y = [1] * len(genuine) + [0] * len(impostor)
    scores = [-d for d in genuine] + [-d for d in impostor]   
    fpr, tpr, thr = roc_curve(y, scores)
    roc_auc = auc(fpr, tpr)
    fnr = 1 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    eer = (fpr[idx] + fnr[idx]) / 2
    eer_thr = -thr[idx]                       
    preds = ([1 if d < eer_thr else 0 for d in genuine] +
             [1 if d < eer_thr else 0 for d in impostor])
    acc = accuracy_score(y, preds)

    print(f'  AUC {roc_auc:.4f} | EER {eer*100:.2f}% | acc@EER {acc*100:.2f}% '
          f'| thr {eer_thr:.3f}')
    print(f'  genuine {len(genuine)} | impostor {len(impostor)}')
    return {'auc': float(roc_auc), 'eer': float(eer),
            'acc_at_eer': float(acc), 'eer_threshold': float(eer_thr),
            'mean_genuine': float(np.mean(genuine)),
            'mean_impostor': float(np.mean(impostor))}


def _val_identity_embeddings(head):
    ds = TripletDataset(DATA_STORE['impersonation']['val'])
    dl = DataLoader(ds, BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=PIN)
    class_embs = {}
    head.eval()
    with torch.no_grad():
        for a, _, _, lbls in dl:
            emb = head(a.to(DEVICE)).cpu()
            for i, l in enumerate(lbls.tolist()):
                class_embs.setdefault(l, []).append(emb[i])
    return class_embs


def identification_metrics(head):
    print('\n[Stage 1] identification metrics\n' )
    class_embs = _val_identity_embeddings(head)
    users = [c for c in class_embs if len(class_embs[c]) >= 2]

    correct = total = 0
    templates = {c: F.normalize(torch.stack(class_embs[c]).mean(0, keepdim=True), p=2, dim=1)
                 for c in users}
    for c in users:
        for e in class_embs[c]:
            sims = {d: F.cosine_similarity(e[None], templates[d]).item() for d in users}
            pred = max(sims, key=sims.get)
            correct += (pred == c); total += 1
    rank1 = float(correct / total) if total else float('nan')

    genuine, impostor = _balanced_pairs(class_embs)
    g = 1 - np.array(genuine); i = 1 - np.array(impostor)        
    def tar_at_far(far):
        if len(i) == 0: return float('nan')
        thr = np.quantile(i, 1 - far)                            
        return float((g >= thr).mean())
    out = {'rank1': rank1, 'tar_at_far_1e-2': tar_at_far(0.01),
           'tar_at_far_1e-3': tar_at_far(0.001)}
    print(f' Rank-1 {rank1*100:.2f}%  TAR@FAR=1% {out["tar_at_far_1e-2"]*100:.2f}% '
          f' TAR@FAR=0.1% {out["tar_at_far_1e-3"]*100:.2f}%')
    return out


class PKSampler(torch.utils.data.Sampler):
    def __init__(self, dataset, P, K, steps_per_epoch=None):
        self.P, self.K = P, K
        self.by_class = {}
        for i, t in enumerate(dataset.targets):
            self.by_class.setdefault(t, []).append(i)
        self.classes = [c for c, idxs in self.by_class.items() if len(idxs) >= 2]
        if len(self.classes) < P:
            raise ValueError(f'Need >= {P} usable classes; found {len(self.classes)}')
        self.steps_per_epoch = steps_per_epoch or max(1, len(dataset.targets) // (P * K))

    def __iter__(self):
        for _ in range(self.steps_per_epoch):
            chosen = random.sample(self.classes, self.P)   
            batch = []
            for c in chosen:
                idxs = self.by_class[c]
                batch.extend(random.sample(idxs, self.K) if len(idxs) >= self.K
                             else random.choices(idxs, k=self.K))
            random.shuffle(batch)
            yield batch

    def __len__(self):
        return self.steps_per_epoch


def _count_usable_classes(dataset, min_per_class=2):
    counts = {}
    for t in dataset.targets:
        counts[t] = counts.get(t, 0) + 1
    return sum(1 for v in counts.values() if v >= min_per_class)


def batch_hard_triplet_loss(embeddings, labels, margin=TRIPLET_MARGIN, soft=False):
    dist = torch.cdist(embeddings, embeddings, p=2)              
    labels = labels.view(-1, 1)
    same = (labels == labels.t())
    B = embeddings.size(0)
    self_mask = torch.eye(B, dtype=torch.bool, device=embeddings.device)
    same_no_self = same & ~self_mask
    diff = ~same

    dist_pos = dist.masked_fill(~same_no_self, -1.0)
    hardest_pos, _ = dist_pos.max(dim=1)

    dist_neg = dist.masked_fill(~diff, float('inf'))
    hardest_neg, _ = dist_neg.min(dim=1)

    valid = (hardest_pos >= 0) & torch.isfinite(hardest_neg)
    if soft:
        loss = F.softplus(hardest_pos - hardest_neg)
    else:
        loss = F.relu(hardest_pos - hardest_neg + margin)
    return loss[valid].mean() if valid.any() else loss.mean() * 0.0


def train_impersonation_hard(backbone, P=16, K=4, epochs=EPOCHS_IMP, margin=TRIPLET_MARGIN,
                              backbone_lr_mult=1.0, soft_margin=False, extra_tag=None):
    print( '\nSTAGE 1 (hard-negative) — batch-hard triplet loss\n')
    tag = f'P{P}_K{K}_{"soft" if soft_margin else "hard"}_lr{backbone_lr_mult:g}'
    if extra_tag:
        tag += f'_{extra_tag}'
    ckpt_path = os.path.join(SAVE_DIR, f'stage1_hard_{tag}.pt')

    head = ImpersonationHead(backbone).to(DEVICE)
    trunk_params = list(backbone.parameters())
    proj_params = list(head.projector.parameters())
    opt = optim.Adam([
        {'params': trunk_params, 'lr': LR * backbone_lr_mult},
        {'params': proj_params,  'lr': LR},
    ])
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    print(f' LR: trunk {LR * backbone_lr_mult:.2e} (x{backbone_lr_mult})  proj {LR:.2e} '
          f'loss {"soft-margin (softplus)" if soft_margin else f"hard margin={margin}"}  ckpt tag={tag}')

    tr_base = RawArrayDataset(DATA_STORE['impersonation']['train'])
    va_base = RawArrayDataset(DATA_STORE['impersonation']['val'])

    P_tr = min(P, _count_usable_classes(tr_base))
    P_va = min(P, _count_usable_classes(va_base))
    if P_tr < P:
        print(f'  [note] train usable identities ({P_tr}) < requested P={P}; using P_train={P_tr}')
    if P_va < P:
        print(f'  [note] val usable identities ({P_va}) < requested P={P}; using P_val={P_va}')

    tr_sampler = PKSampler(tr_base, P=P_tr, K=K)
    va_sampler = PKSampler(va_base, P=P_va, K=K)
    tr = DataLoader(tr_base, batch_sampler=tr_sampler, num_workers=0, pin_memory=PIN)
    va = DataLoader(va_base, batch_sampler=va_sampler, num_workers=0, pin_memory=PIN)
    print(f' params: {count_params(head):,} P_train={P_tr} P_val={P_va} K={K} '
          f' train batches/epoch {len(tr_sampler)} val batches/epoch {len(va_sampler)}')

    hist, best, bad = {'train': [], 'val': []}, math.inf, 0
    for ep in range(1, epochs + 1):
        head.train(); tot = 0.0; nb_ = 0
        for x, y in tr:
            x, y = x.to(DEVICE), y.to(DEVICE)
            loss = batch_hard_triplet_loss(head(x), y, margin, soft=soft_margin)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb_ += 1
        sch.step()
        head.eval(); v = 0.0; nvb = 0
        with torch.no_grad():
            for x, y in va:
                x, y = x.to(DEVICE), y.to(DEVICE)
                v += batch_hard_triplet_loss(head(x), y, margin, soft=soft_margin).item(); nvb += 1
        tl, vl = tot / max(1, nb_), v / max(1, nvb)
        hist['train'].append(tl); hist['val'].append(vl)
        if ep == 1 or ep % 10 == 0:
            print(f'  ep {ep:3d}  train {tl:.4f}  val {vl:.4f}')
        if vl < best:
            best, bad = vl, 0
            torch.save(head.state_dict(), ckpt_path)
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f'  early stop @ {ep}'); break

    json.dump(hist, open(os.path.join(SAVE_DIR, f'stage1_hard_hist_{tag}.json'), 'w'))
    torch.save(backbone.state_dict(), os.path.join(SAVE_DIR, f'backbone_s1_hard_{tag}.pt'))
    head.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    return head


