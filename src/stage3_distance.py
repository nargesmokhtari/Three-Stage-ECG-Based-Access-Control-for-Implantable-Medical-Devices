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
from .preprocessing import _windows

def corr_from_distance(d, lam=LAMBDA_DECAY):
    return float(np.exp(-float(d) / lam))

def _sample_distance(rng, lo_hi):
    lo, hi = lo_hi
    return float(rng.uniform(lo, hi))

def _phase_surrogate(sig, rng):
    sig = np.asarray(sig, float)
    Fc = np.fft.rfft(sig - sig.mean())
    ph = np.exp(1j * rng.uniform(0.0, 2 * np.pi, size=Fc.shape))
    if len(ph):
        ph[0] = 1.0
    return np.fft.irfft(np.abs(Fc) * ph, n=len(sig)).astype(np.float64)

def _independent_source(u, s, rng, mode, all_users=None):
    W = WINDOW_SIZE
    y_co = u['y_lead'][s:s + W].astype(np.float64)
    if mode == 'surrogate':
        return _phase_surrogate(y_co, rng)
    if mode == 'distant':
        starts = [t for t in _windows(u) if abs(t - s) >= STALE_MIN_GAP]
        if not starts:
            return _phase_surrogate(y_co, rng)
        ss = int(starts[int(rng.integers(len(starts)))])
        return u['y_lead'][ss:ss + W].astype(np.float64)
    if mode == 'xsub':
        pool = [w for w in (all_users or []) if w['user_id'] != u['user_id']]
        if not pool:
            return _phase_surrogate(y_co, rng)
        v = pool[int(rng.integers(len(pool)))]
        starts = _windows(v)
        if not starts:
            return _phase_surrogate(y_co, rng)
        ss = int(starts[int(rng.integers(len(starts)))])
        return v['y_lead'][ss:ss + W].astype(np.float64)
    return _phase_surrogate(y_co, rng)

def _distancewindow(u, s, d, rng, src_mode='residual', all_users=None):
    W = WINDOW_SIZE
    if s + W > len(u['x_lead']) or s + W > len(u['y_lead']):
        return None
    x    = u['x_lead'][s:s + W].astype(np.float64)
    y_co = u['y_lead'][s:s + W].astype(np.float64)

    def z(a):
        a = np.asarray(a, float)
        return (a - a.mean()) / (a.std() + 1e-8)

    xz = z(x); yz = z(y_co)
    r_gen = float(np.dot(xz, yz) / len(xz))      
    T = r_gen * corr_from_distance(d)            

    if src_mode == 'residual':
        ez = yz - r_gen * xz                    
    else:
        b  = _independent_source(u, s, rng, src_mode, all_users)
        bz = z(b)
        bz = bz - (np.dot(xz, bz) / np.dot(xz, xz)) * xz   
        ez = bz
    ez = ez / (ez.std() + 1e-8)

    yz_new = T * xz + np.sqrt(max(0.0, 1.0 - T * T)) * ez
    y = yz_new * y_co.std() + y_co.mean()        
    y = y + rng.normal(0.0, NOISE_STD * (np.std(y) + 1e-8), size=W)
    return x, y

def estimated_distance(x_win, y_win, lam=LAMBDA_DECAY):
    x = np.asarray(x_win, float); y = np.asarray(y_win, float)
    if x.std() < 1e-12 or y.std() < 1e-12:
        return float('inf')
    rho = min(max(abs(float(np.corrcoef(x, y)[0, 1])), 1e-6), 1.0)
    return float(-lam * np.log(rho))

def _copresent_window(u, s, rng):
    d = _sample_distance(rng, D_NEAR)
    return _distancewindow(u, s, d, rng, src_mode='residual')


def _distance_window(u, s, attack, rng, all_users=None):
    W = WINDOW_SIZE
    if s + W > len(u['x_lead']):
        return None
    if attack == 'xsub':
        d = _sample_distance(rng, D_FAR)
        return _distancewindow(u, s, d, rng, src_mode='xsub', all_users=all_users)
    if attack == 'stale':
        d = _sample_distance(rng, D_FAR)
        return _distancewindow(u, s, d, rng, src_mode='distant')
    if attack == 'corr':
        x = u['x_lead'][s:s + W].astype(np.float64)
        g = float(rng.uniform(*CORR_GAIN))
        y = g * x + rng.normal(0.0, 0.05 * (x.std() + 1e-8), W)
        y = y + rng.normal(0.0, NOISE_STD * (np.std(y) + 1e-8), size=W)
        return x, y
    if attack == 'noise':
        x = u['x_lead'][s:s + W].astype(np.float64)
        y = rng.standard_normal(W) * (x.std() + 1e-8)
        return x.astype(np.float64), y.astype(np.float64)
    return None
    

def gen_distance(train_u, val_u, attacks=Distance_ATTACKS_TRAIN):
    print('\n[distance] generating raw co-presence windows ')
    out = {}
    for split, group in [('train', train_u), ('val', val_u)]:
        items = []
        for u in group:
            for s in _windows(u):
                w0 = _copresent_window(u, s, RNG)
                if w0 is not None:
                    items.append((w0[0].astype(np.float32), w0[1].astype(np.float32), 0))
                attack = attacks[int(RNG.integers(len(attacks)))]
                w1 = _distance_window(u, s, attack, RNG, all_users=group)
                if w1 is not None:
                    items.append((w1[0].astype(np.float32), w1[1].astype(np.float32), 1))
        out[split] = items
        print(f'  {split}: {len(items)} windows ({len(group)} users)')
    DATA_STORE['distance'] = out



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

def acimd_distance_baseline(val_users, alpha=None, attacks=Distance_ATTACKS_TRAIN, calib_users=None):
    print( '\n[distance] ACIMD correlation BASELINE\n')

    def _collect(users, rng_local):
        ys_, S_, atk_ = [], [], []
        for u in users:
            for s in _windows(u):
                w0 = _copresent_window(u, s, rng_local)
                if w0 is not None:
                    ys_.append(0); S_.append(acimd_similarity(*w0)); atk_.append('genuine')
                a = attacks[int(rng_local.integers(len(attacks)))]
                w1 = _distance_window(u, s, a, rng_local, all_users=users)
                if w1 is not None:
                    ys_.append(1); S_.append(acimd_similarity(*w1)); atk_.append(a)
        return np.array(ys_), np.array(S_), np.array(atk_)

    ys, S_all, atk = _collect(val_users, np.random.default_rng(SEED + 7))

    if alpha is not None:
        a_used = alpha
    elif calib_users is not None:
        ys_c, S_c, _ = _collect(calib_users, np.random.default_rng(SEED + 71))
        a_used = _acimd_best_threshold(S_c, ys_c)
        print(f'  alpha calibrated on a SEPARATE set ({len(calib_users)} users, disjoint from eval)')
    else:
        a_used = _acimd_best_threshold(S_all, ys)
        print('  [warning] alpha calibrated on the SAME set being evaluated (same-set '
              'calibration -- optimistic). Pass calib_users=train_u for a leakage-free number.')

    ps = (S_all < a_used).astype(int)
    acc = float((ys == ps).mean()) if len(ys) else 0.0
    print(f'  overall baseline acc {acc*100:.2f}%  (alpha*={a_used:.3f})')
    per = {}
    for a in ['genuine', *attacks]:
        m = atk == a
        if m.any():
            corr = float((ps[m] == ys[m]).mean())     # genuine->0, attack->1
            per[a] = corr
            print(f'    {a:9s}: {corr*100:6.2f}% correctly handled (n={int(m.sum())})')
    return {'baseline_accuracy': acc, 'per_attack': per, 'alpha': float(a_used)}


def cnn_distance_per_attack(distance_head, val_users, attacks=Distance_ATTACKS_TRAIN, thr=0.5):
    print('\n[distance] CNN per-attack evaluation\n')
    distance_head.eval()
    rng = np.random.default_rng(SEED + 7)

    recs = []                                   
    for u in val_users:
        for s in _windows(u):
            w0 = _copresent_window(u, s, rng)
            if w0 is not None:
                recs.append((w0[0], w0[1], 0, 'genuine'))
            for a in attacks:
                w1 = _distance_window(u, s, a, rng, all_users=val_users)
                if w1 is not None:
                    recs.append((w1[0], w1[1], 1, a))

    probs = np.empty(len(recs), dtype=np.float64)
    with torch.no_grad():
        for i in range(0, len(recs), BATCH_SIZE):
            chunk = recs[i:i + BATCH_SIZE]
            batch = torch.stack([
                torch.from_numpy(np.stack([x, y], axis=0).astype(np.float32))
                for x, y, _, _ in chunk]).to(DEVICE)
            probs[i:i + len(chunk)] = torch.sigmoid(distance_head(batch)).cpu().numpy()

    ys  = np.array([r[2] for r in recs])
    tag = np.array([r[3] for r in recs])
    preds = (probs > thr).astype(int)

    acc = float((preds == ys).mean()) if len(ys) else 0.0
    overall_auc = (float(auc(*roc_curve(ys, probs)[:2]))
                   if len(np.unique(ys)) == 2 else float('nan'))
    print(f'  overall   acc {acc*100:.2f}%  | AUC {overall_auc:.4f}  (thr={thr})')

    gen_mask = tag == 'genuine'
    gen_probs = probs[gen_mask]
    per = {}
    if gen_mask.any():
        g_ok = float((preds[gen_mask] == 0).mean())
        per['genuine'] = {'handled': g_ok, 'n': int(gen_mask.sum())}
        print(f'    {"genuine":9s}: {g_ok*100:6.2f}% correctly accepted (n={int(gen_mask.sum())})')
    for a in attacks:
        m = tag == a
        if not m.any():
            continue
        a_ok = float((preds[m] == 1).mean())
        if gen_mask.any() and m.sum():
            y_pair = np.r_[np.zeros(int(gen_mask.sum())), np.ones(int(m.sum()))]
            s_pair = np.r_[gen_probs, probs[m]]
            fpr, tpr, _ = roc_curve(y_pair, s_pair); a_auc = float(auc(fpr, tpr))
        else:
            a_auc = float('nan')
        per[a] = {'caught': a_ok, 'auc': a_auc, 'n': int(m.sum())}
        print(f'    {a:9s}: {a_ok*100:6.2f}% caught   | AUC(gen vs {a}) {a_auc:.4f} (n={int(m.sum())})')

    return {'cnn_accuracy': acc, 'cnn_auc': overall_auc,
            'per_attack': per, 'threshold': thr}


