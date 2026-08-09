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

#  pre-processing: zero-phase band-pass , Pan-Tompkins R-peak detection
class ECGPreprocessor:
    def __init__(self, fs: int = FS):
        self.fs = fs
        self.sos_bp  = butter(4, [0.5, 40.0], btype='band', fs=fs, output='sos')
        self.sos_qrs = butter(2, [5.0, 15.0], btype='band', fs=fs, output='sos')

    def filter_signal(self, sig: np.ndarray) -> np.ndarray:
        sig = np.asarray(sig, dtype=np.float64)
        if len(sig) <= 27:                      # padding
            return sig.astype(np.float32)
        return sosfiltfilt(self.sos_bp, sig).astype(np.float32)

    def detect_r_peaks(self, sig: np.ndarray) -> np.ndarray:
        sig = np.asarray(sig, dtype=np.float64)
        if len(sig) <= 27:
            return np.array([], dtype=int)
        bp  = sosfiltfilt(self.sos_qrs, sig)
        drv = np.ediff1d(bp, to_begin=0.0)
        sq  = drv ** 2
        win = max(1, int(0.15 * self.fs))       # 150 ms
        mwi = np.convolve(sq, np.ones(win) / win, mode='same')

        init = min(int(2 * self.fs), len(mwi))
        spk  = float(np.max(mwi[:init]))
        npk  = float(np.mean(mwi[:init]))
        thr  = npk + 0.25 * (spk - npk)

        peaks, refr, last = [], int(0.2 * self.fs), -10 ** 9
        for i in range(1, len(mwi) - 1):
            if mwi[i] > mwi[i - 1] and mwi[i] >= mwi[i + 1]:
                if mwi[i] >= thr and (i - last) >= refr:
                    peaks.append(i)
                    last = i
                    spk = 0.125 * mwi[i] + 0.875 * spk
                else:
                    npk = 0.125 * mwi[i] + 0.875 * npk
                thr = npk + 0.25 * (spk - npk)
        return np.array(peaks, dtype=int)

_PREP = ECGPreprocessor(FS)


def _windows(u):
    sig_len = min(len(u['x_lead']), len(u['y_lead']))
    starts, s = [], 0
    while s + WINDOW_SIZE <= sig_len - max(REPLAY_DELAY[1], READER_LATENCY[1]) - Distance_MARGIN:
        starts.append(s); s += WINDOW_STEP
    return starts[:MAX_WIN_USER]


# data loading : THEW .ecg per-user filtered leads + R-peaks
def collect_ecg_paths(roots):
    paths = []
    for root in roots:
        if not os.path.isdir(root):
            print(f'  WARNING: path not found: {root}')
            continue
        for dp, _, fns in os.walk(root):
            for fn in fns:
                if fn.endswith('.ecg'):
                    paths.append(os.path.join(dp, fn))
    paths = sorted(paths)
    print(f'  Found {len(paths)} .ecg files')
    return paths

def load_users(roots, n_users, elements):
    users, seen = [], set()
    for fpath in collect_ecg_paths(roots):
        if len(users) >= n_users:
            break
        uid = os.path.splitext(os.path.basename(fpath))[0]
        if uid in seen:                          # duplicate user_id -> drop it
            print(f'  SKIP {uid}: duplicate user_id, dropping repeat')
            continue
        try:
            h = Holter(fpath)
            h.load_data()
            if len(h.lead) < 2:
                print(f'  SKIP {uid}: <2 leads'); continue
            x = np.asarray(h.lead[0].data[:elements], dtype=np.float32)
            y = np.asarray(h.lead[1].data[:elements], dtype=np.float32)
            need = WINDOW_SIZE + max(REPLAY_DELAY[1], READER_LATENCY[1]) + Distance_MARGIN
            if len(x) < need or len(y) < need:
                print(f'  SKIP {uid}: too short ({len(x)})'); continue
            x = _PREP.filter_signal(x)
            y = _PREP.filter_signal(y)
            seen.add(uid)
            users.append({'user_id': uid, 'x_lead': x, 'y_lead': y,
                          'r_peaks': _PREP.detect_r_peaks(x)})
            print(f'  loaded {uid}  ({len(x)} samples, '
                  f'{len(users[-1]["r_peaks"])} R-peaks)')
        except Exception as e:
            print(f'  SKIP {uid}: {e}')
    print(f'  -> {len(users)} unique subjects loaded')
    return users

def split_users(users):
    sh = users.copy()
    random.Random(SEED).shuffle(sh)
    n_tr = int(len(sh) * TRAIN_RATIO)
    tr, va = sh[:n_tr], sh[n_tr:]
    print(f'  User split: {len(tr)} train / {len(va)} val')
    return tr, va


