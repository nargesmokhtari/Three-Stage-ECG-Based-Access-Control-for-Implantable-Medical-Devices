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
from .stage1_impersonation import _val_identity_embeddings, _balanced_pairs
from .datasets import RawArrayDataset
from .stage2_replay import _delayed_window, _sample_delay
from .stage3_distance import _distance_window
from .preprocessing import _windows

FIGURES_DIR = os.path.join(RESULTS_DIR, 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)


def _save(fig, name):
    path = os.path.join(FIGURES_DIR, f'{name}.png')
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved -> {path}')
    return path


def _collect_binary_scores(head, name):
    va = RawArrayDataset(DATA_STORE[name]['val'])
    dl = DataLoader(va, BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=PIN)
    head.eval()
    ys, probs = [], []
    with torch.no_grad():
        for x, y in dl:
            probs.extend(torch.sigmoid(head(x.to(DEVICE))).cpu().numpy())
            ys.extend(np.asarray(y))
    return np.array(ys), np.array(probs)


#training curves for all stages
def fig_training_curves():
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    specs = [('stage1_hist.json', 'Stage 1 (Impersonation)', ['train', 'val']),
             ('replay_hist.json', 'Stage 2 (Replay)', ['train', 'val']),
             ('distance_hist.json', 'Stage 3 (Distance)', ['train', 'val']),
             ('joint_multitask_hist.json', 'Stage 4 (Joint)', ['total', 'imp', 'rep', 'dist'])]
    for ax, (fname, title, keys) in zip(axes, specs):
        path = os.path.join(SAVE_DIR, fname)
        try:
            hist = json.load(open(path))
            for k in keys:
                if k in hist:
                    ax.plot(hist[k], label=k)
            ax.set_title(title); ax.set_xlabel('epoch'); ax.legend(fontsize=8)
        except Exception as e:
            ax.set_title(f'{title} (skipped: {e})'); ax.axis('off')
    fig.suptitle('Training curves', fontweight='bold')
    return _save(fig, 'fig1_training_curves')


# ROC curves Stage 1 identity + Stage 2 replay + Stage 3 distance
def fig_roc_curves(imp_head, rep_head, distance_head):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    try:
        class_embs = _val_identity_embeddings(imp_head)
        genuine, impostor = _balanced_pairs(class_embs)
        y = [1] * len(genuine) + [0] * len(impostor)
        scores = [-d for d in genuine] + [-d for d in impostor]
        fpr, tpr, _ = roc_curve(y, scores); roc_auc = auc(fpr, tpr)
        axes[0].plot(fpr, tpr, label=f'AUC={roc_auc:.4f}')
        axes[0].plot([0, 1], [0, 1], '--', color='gray')
        axes[0].set_title('Stage 1: Identity ROC'); axes[0].legend()
    except Exception as e:
        axes[0].set_title(f'Stage 1 (skipped: {e})'); axes[0].axis('off')

    for ax, (head, name, title) in zip(axes[1:], [(rep_head, 'replay', 'Stage 2: Replay ROC'),
                                                     (distance_head, 'distance', 'Stage 3: Distance ROC')]):
        try:
            ys, probs = _collect_binary_scores(head, name)
            fpr, tpr, _ = roc_curve(ys, probs); roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, label=f'AUC={roc_auc:.4f}')
            ax.plot([0, 1], [0, 1], '--', color='gray')
            ax.set_title(title); ax.legend()
        except Exception as e:
            ax.set_title(f'{title} (skipped: {e})'); ax.axis('off')

    for ax in axes:
        ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
    fig.suptitle('ROC curves', fontweight='bold')
    return _save(fig, 'fig2_roc_curves')


# confusion matrices (Stage 2 + Stage 3) 
def fig_confusion_matrices(rep_head, distance_head):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, (head, name, title) in zip(axes, [(rep_head, 'replay', 'Stage 2 (Replay)'),
                                                 (distance_head, 'distance', 'Stage 3 (Distance)')]):
        try:
            ys, probs = _collect_binary_scores(head, name)
            cm = confusion_matrix(ys, (probs > 0.5).astype(int))
            im = ax.imshow(cm, cmap='Blues')
            for (i, j), v in np.ndenumerate(cm):
                ax.text(j, i, str(v), ha='center', va='center')
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
            ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title(title)
        except Exception as e:
            ax.set_title(f'{title} (skipped: {e})'); ax.axis('off')
    fig.suptitle('Confusion matrices', fontweight='bold')
    return _save(fig, 'fig3_confusion')


# Stage-3 per-attack accuracy, CNN vs ACIMD baseline 
def fig_baseline_vs_cnn(distance_cnn_breakdown, distance_acimd, attacks=Distance_ATTACKS_TRAIN):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    labels = ['genuine', *attacks]
    base_v = [100 * distance_acimd['per_attack'].get(a, np.nan) for a in labels]
    cnn_v = []
    for a in labels:
        if a == 'genuine':
            cnn_v.append(100 * distance_cnn_breakdown['per_attack'].get('genuine', {}).get('handled', np.nan))
        else:
            cnn_v.append(100 * distance_cnn_breakdown['per_attack'].get(a, {}).get('caught', np.nan))
    x = np.arange(len(labels)); w = 0.35
    ax.bar(x - w/2, base_v, w, label='ACIMD baseline')
    ax.bar(x + w/2, cnn_v, w, label='CNN (no-GAP)')
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel('% correctly handled'); ax.set_title('Stage 3: baseline vs CNN, per attack')
    ax.legend()
    return _save(fig, 'fig4_baseline_vs_cnn')


# adaptive-attack robustness (Stage 2 + Stage 3) 
def fig_adaptive_robustness(replay_adaptive, distance_adaptive):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (res, title) in zip(axes, [(replay_adaptive, 'Stage 2 (Replay)'),
                                         (distance_adaptive, 'Stage 3 (Distance)')]):
        keys = [k for k in res.keys() if k != 'n_samples']
        vals = [res[k] for k in keys]
        ax.bar(range(len(keys)), vals, color='steelblue')
        ax.set_xticks(range(len(keys))); ax.set_xticklabels(keys, rotation=30, ha='right', fontsize=8)
        ax.set_ylabel('% caught'); ax.set_title(title); ax.set_ylim(0, 100)
    fig.suptitle('Robustness to phase-aware / adaptive attacks', fontweight='bold')
    return _save(fig, 'fig5_adaptive_robustness')


# equivariance probe (Stage1 GAP vs Stage2/3 no-GAP sensitivity) 
def fig_equivariance(equiv):
    shifts = sorted(equiv.keys(), key=lambda s: int(s))
    s1 = [equiv[s]['stage1_mean_cosine_distance'] for s in shifts]
    s2 = [equiv[s]['stage2_mean_abs_output_delta'] for s in shifts]
    s3 = [equiv[s]['stage3_mean_abs_output_delta'] for s in shifts]
    x = np.arange(len(shifts)); w = 0.25
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(x - w, s1, w, label='Stage1 cos-dist (GAP)')
    ax.bar(x,     s2, w, label='Stage2 |Δp| (no-GAP)')
    ax.bar(x + w, s3, w, label='Stage3 |Δp| (no-GAP)')
    ax.set_xticks(x); ax.set_xticklabels([f'{s} samples' for s in shifts])
    ax.set_title('Equivariance probe: sensitivity to a small time shift')
    ax.legend()
    return _save(fig, 'fig6_equivariance')


#  example raw two-lead signal windows
def fig_example_signals(val_users, n_users=1):
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    u = val_users[0]
    rng = np.random.default_rng(SEED + 1)
    s = _windows(u)[0]
    x = u['x_lead'][s:s + WINDOW_SIZE]
    y_genuine = u['y_lead'][s:s + WINDOW_SIZE]
    w_replay = _delayed_window(u, s, _sample_delay(rng, REPLAY_DELAY), rng, apply_distortion=True)
    w_corr = _distance_window(u, s, 'corr', rng, all_users=val_users)

    t = np.arange(WINDOW_SIZE) / FS
    axes[0].plot(t, x, label='lead x (IMD)'); axes[0].plot(t, y_genuine, label='lead y (genuine)', alpha=0.8)
    axes[0].set_title('Genuine co-present pair'); axes[0].legend(fontsize=8)
    if w_replay is not None:
        axes[1].plot(t, w_replay[0], label='lead x'); axes[1].plot(t, w_replay[1], label='lead y (replayed, HW-distorted)', alpha=0.8)
        axes[1].set_title('Replay attack (~1 cardiac cycle delay + hardware distortion)'); axes[1].legend(fontsize=8)
    if w_corr is not None:
        axes[2].plot(t, w_corr[0], label='lead x'); axes[2].plot(t, w_corr[1], label='lead y (corr forgery = g*x)', alpha=0.8)
        axes[2].set_title("Distance attack: amplitude-matched forgery ('corr')"); axes[2].legend(fontsize=8)
    axes[-1].set_xlabel('time (s)')
    fig.suptitle(f'Example raw two-lead windows -- user {u["user_id"]}', fontweight='bold')
    return _save(fig, 'fig7_example_signals')


#  model complexity / efficiency 
def fig_complexity(complexity, eff):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    comps = ['backbone', 'replay_head', 'distance_head']
    axes[0].bar(comps, [complexity.get(c, 0) for c in comps], color='darkorange')
    axes[0].set_ylabel('unique trainable params'); axes[0].set_title('Model complexity')
    axes[0].tick_params(axis='x', rotation=20)

    lat = [eff[c]['latency_ms'] for c in comps]
    axes[1].bar(comps, lat, color='seagreen')
    axes[1].set_ylabel('ms / window (CPU or GPU)'); axes[1].set_title('Inference latency')
    axes[1].tick_params(axis='x', rotation=20)
    return _save(fig, 'fig8_complexity')


