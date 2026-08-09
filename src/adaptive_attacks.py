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
from .stage2_replay import _sample_delay, _delayed_window
from .stage3_distance import _distance_window
from .attack_simulation import apply_hardware_distortion, _sample_snr_db
from .preprocessing import _windows



def _replay_window_timewarp(u, s, rng, delay_range=REPLAY_DELAY, warp_amp_range=(2, 6),
                             apply_distortion=True):
    
    W = WINDOW_SIZE
    xlen, ylen = len(u['x_lead']), len(u['y_lead'])
    if s + W > xlen:
        return None
    tau = _sample_delay(rng, delay_range)
    warp_amp = rng.uniform(*warp_amp_range)
    t = np.arange(W)
    warp = warp_amp * np.sin(2 * np.pi * t / W + rng.uniform(0, 2 * np.pi))
    idx = np.round(s + tau + t + warp).astype(int)
    if idx.min() < 0 or idx.max() >= ylen:
        return None
    x = u['x_lead'][s:s + W]
    y = u['y_lead'][idx].astype(np.float64).copy()
    if apply_distortion:
        y = apply_hardware_distortion(y, snr_db=_sample_snr_db(rng), rng=rng)
    else:
        y = y + rng.normal(0.0, NOISE_STD * (np.std(y) + 1e-8), size=y.shape)
    return x, y


def _replay_window_allpass(u, s, rng, delay_range=REPLAY_DELAY, a_range=(-0.85, 0.85),
                            apply_distortion=True):
    W = WINDOW_SIZE
    xlen, ylen = len(u['x_lead']), len(u['y_lead'])
    if s + W > xlen:
        return None
    tau = _sample_delay(rng, delay_range)
    idx = s + tau + np.arange(W)
    if idx.min() < 0 or idx.max() >= ylen:
        return None
    x = u['x_lead'][s:s + W]
    y = u['y_lead'][idx].astype(np.float64).copy()
    a = float(rng.uniform(*a_range))
    y = lfilter([-a, 1.0], [1.0, -a], y)
    if apply_distortion:
        y = apply_hardware_distortion(y, snr_db=_sample_snr_db(rng), rng=rng)
    else:
        y = y + rng.normal(0.0, NOISE_STD * (np.std(y) + 1e-8), size=y.shape)
    return x, y


def adversarial_replay_attack(u, s, rep_head, rng, n_iters=60, step=0.01, lag_tolerance=15):
    W = WINDOW_SIZE
    w0 = _delayed_window(u, s, _sample_delay(rng, REPLAY_DELAY), rng, apply_distortion=True)
    if w0 is None:
        return None
    x, y0 = w0

    def lag_of(y_cand):
        xc = np.correlate(x - np.mean(x), y_cand - np.mean(y_cand), mode='full')
        return abs(int(np.argmax(xc)) - (len(x) - 1))

    def score(y_cand):
        t = torch.from_numpy(np.stack([x, y_cand], axis=0).astype(np.float32)).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            return torch.sigmoid(rep_head(t)).item()

    base_lag = lag_of(y0)
    best_y, best_p = y0.copy(), score(y0)
    scale = step * (np.std(x) + 1e-8)
    for _ in range(n_iters):
        cand = best_y + rng.normal(0.0, scale, W)
        if abs(lag_of(cand) - base_lag) > lag_tolerance:
            continue
        p = score(cand)
        if p < best_p:
            best_p, best_y = p, cand
    return x, best_y


def eval_adaptive_replay_attacks(rep_head, val_users, n_samples=200, seed_offset=77):
    rng = np.random.default_rng(SEED + seed_offset)
    rep_head.eval()

    candidates = [(u, s) for u in val_users for s in _windows(u)]
    rng.shuffle(candidates)
    candidates = candidates[:n_samples]

    def score(x_win, y_win):
        t = torch.from_numpy(np.stack([x_win, y_win], axis=0).astype(np.float32)).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            return torch.sigmoid(rep_head(t)).item()

    def _run(name, gen_fn):
        caught = 0; total = 0
        for u, s in candidates:
            w = gen_fn(u, s)
            if w is None:
                continue
            p = score(*w)
            caught += int(p > 0.5); total += 1
        rate = 100.0 * caught / total if total else float('nan')
        print(f'  [{name:32s}] caught {caught:4d}/{total:4d} = {rate:6.2f}%')
        return rate, total

    print('\n' + '-' * 60 + '\n[Stage 2] robustness to phase-aware / adaptive replay attacks\n' + '-' * 60)
    out = {}
    out['naive_replay'], n0 = _run(
        'naive replay (const delay + HW distortion)',
        lambda u, s: _delayed_window(u, s, _sample_delay(rng, REPLAY_DELAY), rng, apply_distortion=True))
    out['replay_timewarp'], n1 = _run(
        'replay_timewarp', lambda u, s: _replay_window_timewarp(u, s, rng))
    out['replay_allpass'], n2 = _run(
        'replay_allpass', lambda u, s: _replay_window_allpass(u, s, rng))
    print('  running query-based adversarial search (slow, one classifier call per iteration) ...')
    out['replay_adversarial'], n3 = _run(
        'replay_adversarial (query search)', lambda u, s: adversarial_replay_attack(u, s, rep_head, rng))
    out['n_samples'] = {'naive_replay': n0, 'replay_timewarp': n1,
                         'replay_allpass': n2, 'replay_adversarial': n3}
    return out

#  ADAPTIVE / PHASE-AWARE ATTACKS FOR STAGE 3 (DISTANCE) 
#  adapted to raw-signal scoring, built on v14's own _distance_window
#  'corr' generator (amplitude-matched forgery y = g*x + noise).

def _distance_window_corr_delay(u, s, rng, delay_range=(-6, 6)):
    W = WINDOW_SIZE
    tau = int(rng.integers(delay_range[0], delay_range[1] + 1))
    lo = s + tau
    if lo < 0 or lo + W > len(u['x_lead']) or s + W > len(u['x_lead']):
        return None
    x = u['x_lead'][s:s + W].astype(np.float64)
    x_shifted = u['x_lead'][lo:lo + W].astype(np.float64)
    g = float(rng.uniform(*CORR_GAIN))
    y = g * x_shifted + rng.normal(0.0, 0.05 * (x_shifted.std() + 1e-8), W)
    y = y + rng.normal(0.0, NOISE_STD * (np.std(y) + 1e-8), size=W)
    return x, y


def _distance_window_corr_allpass(u, s, rng, a_range=(-0.85, 0.85)):
    W = WINDOW_SIZE
    if s + W > len(u['x_lead']):
        return None
    x = u['x_lead'][s:s + W].astype(np.float64)
    a = float(rng.uniform(*a_range))
    x_ap = lfilter([-a, 1.0], [1.0, -a], x)
    g = float(rng.uniform(*CORR_GAIN))
    y = g * x_ap + rng.normal(0.0, 0.05 * (np.std(x_ap) + 1e-8), W)
    y = y + rng.normal(0.0, NOISE_STD * (np.std(y) + 1e-8), size=W)
    return x, y


def adversarial_phase_attack(u, s, distance_head, rng, n_iters=60, step=0.01, corr_floor=0.9):
    W = WINDOW_SIZE
    if s + W > len(u['x_lead']):
        return None
    x = u['x_lead'][s:s + W].astype(np.float64)
    g = float(rng.uniform(*CORR_GAIN))
    y = g * x + rng.normal(0.0, 0.05 * (x.std() + 1e-8), W)

    def score(y_cand):
        t = torch.from_numpy(np.stack([x, y_cand], axis=0).astype(np.float32)).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            return torch.sigmoid(distance_head(t)).item()

    def corr(y_cand):
        if np.std(y_cand) < 1e-12:
            return 0.0
        return abs(float(np.corrcoef(x, y_cand)[0, 1]))

    best_y, best_p = y.copy(), score(y)
    scale = step * (x.std() + 1e-8)
    for _ in range(n_iters):
        cand = best_y + rng.normal(0.0, scale, W)
        if corr(cand) < corr_floor:
            continue
        p = score(cand)
        if p < best_p:
            best_p, best_y = p, cand
    return x, best_y


def eval_adaptive_attacks(distance_head, val_users, n_samples=200, seed_offset=77):
    rng = np.random.default_rng(SEED + seed_offset)
    distance_head.eval()

    candidates = [(u, s) for u in val_users for s in _windows(u)]
    rng.shuffle(candidates)
    candidates = candidates[:n_samples]

    def score(x_win, y_win):
        t = torch.from_numpy(np.stack([x_win, y_win], axis=0).astype(np.float32)).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            return torch.sigmoid(distance_head(t)).item()

    def _run(name, gen_fn):
        caught = 0; total = 0
        for u, s in candidates:
            w = gen_fn(u, s)
            if w is None:
                continue
            p = score(*w)
            caught += int(p > 0.5); total += 1
        rate = 100.0 * caught / total if total else float('nan')
        print(f'  [{name:28s}] caught {caught:4d}/{total:4d} = {rate:6.2f}%')
        return rate, total

    print('\n' + '-' * 60 + '\n[Stage 3] robustness to phase-aware / adaptive attacks\n' + '-' * 60)
    out = {}
    out['naive_corr'], n0 = _run(
        'corr (naive, g*x)', lambda u, s: _distance_window(u, s, 'corr', rng, all_users=val_users))
    out['corr_delay'], n1 = _run(
        'corr_delay (small const lag)', lambda u, s: _distance_window_corr_delay(u, s, rng))
    out['corr_allpass'], n2 = _run(
        'corr_allpass (random all-pass)', lambda u, s: _distance_window_corr_allpass(u, s, rng))
    print('  running query-based adversarial search (slow, one classifier call per iteration) ...')
    out['corr_adversarial'], n3 = _run(
        'corr_adversarial (query search)', lambda u, s: adversarial_phase_attack(u, s, distance_head, rng))
    out['n_samples'] = {'naive_corr': n0, 'corr_delay': n1,
                         'corr_allpass': n2, 'corr_adversarial': n3}
    return out


