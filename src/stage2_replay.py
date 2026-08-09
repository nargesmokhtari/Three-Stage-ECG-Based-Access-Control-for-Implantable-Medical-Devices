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
from .attack_simulation import apply_hardware_distortion, _sample_snr_db
from .preprocessing import _windows

def _sample_delay(rng, lo_hi) -> int:
    lo, hi = lo_hi
    return int(rng.integers(lo, hi + 1))

def _delayed_window(u, s, delay, rng, apply_distortion=False):
    W = WINDOW_SIZE
    xlen, ylen = len(u['x_lead']), len(u['y_lead'])
    if s + W > xlen:
        return None
    x = u['x_lead'][s:s + W]
    idx = s + delay + np.arange(W)                     
    if idx.min() < 0 or idx.max() >= ylen:
        return None
    y = u['y_lead'][idx].astype(np.float64).copy()
    if apply_distortion:
        y = apply_hardware_distortion(y, snr_db=_sample_snr_db(rng), rng=rng)
    else:
        y = y + rng.normal(0.0, NOISE_STD * (np.std(y) + 1e-8), size=y.shape)
    return x, y

def gen_replay(train_u, val_u, name, lo_hi_0, lo_hi_1):
    print(f'\n[{name}] generating raw windows ')
    out = {}
    for split, group in [('train', train_u), ('val', val_u)]:
        items = []
        for u in group:                                              
            for s in _windows(u):                                    
                for label, rng_delay in [(0, lo_hi_0), (1, lo_hi_1)]: 
                    d = _sample_delay(RNG, rng_delay)                 
                    w = _delayed_window(u, s, d, RNG, apply_distortion=(label == 1))
                    if w is None:
                        continue
                    x, y = w
                    items.append((x.astype(np.float32), y.astype(np.float32), label))
        out[split] = items
        print(f'  {split}: {len(items)} windows ({len(group)} users)')
    DATA_STORE[name] = out


def xcorr_baseline(val_users, lo_hi_0, lo_hi_1, lag_thr, name):
    print( f'\n[{name}] cross-correlation BASELINE\n')
    rng = np.random.default_rng(SEED + 7)
    ys, ps = [], []
    for u in val_users:
        for s in _windows(u):
            for label, rng_delay in [(0, lo_hi_0), (1, lo_hi_1)]:
                d = _sample_delay(rng, rng_delay)
                w = _delayed_window(u, s, d, rng, apply_distortion=(label == 1))
                if w is None:
                    continue
                x, y = w
                xc = np.correlate(x - np.mean(x), y - np.mean(y), mode='full')
                lag = abs(int(np.argmax(xc)) - (len(x) - 1))
                ys.append(label); ps.append(1 if lag >= lag_thr else 0)
    acc = accuracy_score(ys, ps)
    print(f'  baseline acc {acc*100:.2f}%  (threshold = {lag_thr} samples)')
    return {'baseline_accuracy': float(acc)}

