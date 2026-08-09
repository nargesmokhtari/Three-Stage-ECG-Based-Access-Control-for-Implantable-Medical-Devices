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
from .plotting import _collect_binary_scores


def _rule_of_three_upper_bound(n):
    return 3.0 / n if n > 0 else float('nan')


def stringent_far_table(head, name, target_fars=(1e-2, 1e-3, 1e-4), n_boot=1000, seed=SEED):
    ys, probs = _collect_binary_scores(head, name)
    genuine = probs[ys == 0]
    attack = probs[ys == 1]
    n_attack = len(attack)
    n_genuine = len(genuine)
    print(f'\n[{name}] stringent-FAR table (n_genuine={n_genuine}, n_attack={n_attack})')

    rows = []
    for target in target_fars:
        floor = 1.0 / n_attack if n_attack else float('inf')
        below_floor = target < floor
        sorted_attack = np.sort(attack)
        k = int(np.floor(target * n_attack))
        k = min(max(k, 0), max(n_attack - 1, 0))
        thr = float(sorted_attack[k]) if n_attack else 0.5
        far_actual = float((attack < thr).mean()) if n_attack else float('nan')
        tar = float((genuine < thr).mean()) if n_genuine else float('nan')

        rng = np.random.default_rng(seed + int(target * 1e6) % 10_000)
        boot_tars = []
        if n_genuine:
            for _ in range(n_boot):
                idx = rng.integers(0, n_genuine, size=n_genuine)
                boot_tars.append(float((genuine[idx] < thr).mean()))
            tar_lo, tar_hi = np.percentile(boot_tars, [2.5, 97.5])
        else:
            tar_lo = tar_hi = float('nan')

        note = None
        if below_floor:
            ub = _rule_of_three_upper_bound(n_attack)
            note = (f'target FAR {target:.0e} is below this val set\'s measurement '
                    f'floor (1/n_attack = {floor:.1e}); FAR is reported as the '
                    f'closest achievable point, and the true FAR at this operating '
                    f'point cannot be distinguished from 0 with n={n_attack} attack '
                    f'windows -- 95% upper bound if 0 attacks were observed would be '
                    f'~{ub:.1e}. More attack windows (or a parametric tail model) '
                    f'are needed for a trustworthy FAR<=1e-4 claim.')
        rows.append({
            'target_far': target, 'threshold': thr, 'far_actual': far_actual,
            'tar': tar, 'tar_ci95': (float(tar_lo), float(tar_hi)),
            'below_measurement_floor': below_floor, 'note': note,
        })
        flag = '  [BELOW FLOOR -- see note]' if below_floor else ''
        print(f'  target FAR={target:8.0e}  thr={thr:.3f}  '
              f'measured FAR={far_actual:.2e}  TAR={tar*100:6.2f}%  '
              f'95% CI=({tar_lo*100:.2f}%, {tar_hi*100:.2f}%){flag}')
        if note:
            print(f'    -> {note}')
    return rows


def stringent_far_report(rep_head, distance_head):
    print('=' * 70)
    print('Stage 2/3 stringent-FAR robustness (revision point: "Robustness at '
          'stringent FAR levels required for medical safety, e.g. FAR<=1e-4, '
          'is not investigated for Stages 2 and 3")')
    print('=' * 70)
    rep_rows = stringent_far_table(rep_head, 'replay')
    dist_rows = stringent_far_table(distance_head, 'distance')
    return {'replay': rep_rows, 'distance': dist_rows}


far_report = stringent_far_report(rep_head, distance_head)

