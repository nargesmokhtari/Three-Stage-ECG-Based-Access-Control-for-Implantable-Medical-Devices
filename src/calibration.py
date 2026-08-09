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
from .plotting import _collect_binary_scores, _save



def calibrate_binary_threshold(head, name, target_genuine_pass=0.90, thresholds=None):
    ys, probs = _collect_binary_scores(head, name)          # ys: 0=genuine/fresh, 1=attack
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)

    genuine_mask = ys == 0
    attack_mask = ys == 1

    results = []
    for thr in thresholds:
        preds = (probs > thr).astype(int)                    # 1 = classified as attack
        genuine_pass_rate = float((preds[genuine_mask] == 0).mean()) if genuine_mask.any() else float('nan')
        attack_caught_rate = float((preds[attack_mask] == 1).mean()) if attack_mask.any() else float('nan')
        results.append({
            'threshold': float(thr),
            'genuine_pass_rate': genuine_pass_rate,           
            'attack_caught_rate': attack_caught_rate,         
            'bpcer': 1.0 - genuine_pass_rate,
            'apcer': 1.0 - attack_caught_rate,
        })

    candidates = [r for r in results if r['genuine_pass_rate'] >= target_genuine_pass]
    if not candidates:
        best = max(results, key=lambda r: r['genuine_pass_rate'])
        print(f'  [{name}] [warning] no threshold reaches genuine_pass_rate >= '
              f'{target_genuine_pass*100:.0f}%; best achievable is '
              f'{best["genuine_pass_rate"]*100:.2f}% at thr={best["threshold"]:.3f}')
    else:
        best = max(candidates, key=lambda r: (r['attack_caught_rate'], -r['threshold']))

    print(f'  [{name}] calibrated threshold = {best["threshold"]:.3f}  '
          f'(target genuine_pass >= {target_genuine_pass*100:.0f}%)')
    print(f'  [{name}] genuine_pass_rate = {best["genuine_pass_rate"]*100:.2f}%  '
          f'(BPCER = {best["bpcer"]*100:.2f}%)')
    print(f'  [{name}] attack_caught_rate = {best["attack_caught_rate"]*100:.2f}%  '
          f'(APCER = {best["apcer"]*100:.2f}%)')
    return best, results


def fig_threshold_calibration(results, best, name):
    thr = [r['threshold'] for r in results]
    bpcer = [100 * r['bpcer'] for r in results]
    apcer = [100 * r['apcer'] for r in results]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(thr, bpcer, label='BPCER (genuine rejected)', color='crimson')
    ax.plot(thr, apcer, label='APCER (attacks accepted)', color='steelblue')
    ax.axvline(best['threshold'], color='gray', linestyle='--',
               label=f"calibrated thr={best['threshold']:.3f}")
    ax.axvline(0.5, color='black', linestyle=':', alpha=0.5, label='default thr=0.5')
    ax.set_xlabel('threshold'); ax.set_ylabel('% error rate')
    ax.set_title(f'{name}: BPCER / APCER vs threshold')
    ax.legend(fontsize=8)
    return _save(fig, f'fig9_threshold_calibration_{name}')


