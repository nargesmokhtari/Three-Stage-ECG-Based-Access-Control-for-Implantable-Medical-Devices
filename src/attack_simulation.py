"""
Hardware-distortion realism layer for replay-attack simulation (noise, clipping, low-pass).
"""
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


def _sample_snr_db(rng=None):
    if rng is not None:
        return float(rng.uniform(*REPLAY_SNR_DB_RANGE))
    return float(np.random.uniform(*REPLAY_SNR_DB_RANGE))


def apply_hardware_distortion(signal, snr_db=15, rng=None):
    signal = np.asarray(signal, dtype=np.float64)

    snr_linear = 10 ** (snr_db / 10)
    signal_power = np.mean(signal ** 2) + 1e-12
    noise_power = signal_power / snr_linear
    if rng is not None:
        noise = rng.normal(0, np.sqrt(noise_power), signal.shape)
    else:
        noise = np.random.normal(0, np.sqrt(noise_power), signal.shape)
    distorted = signal + noise

    std = np.std(distorted) + 1e-12
    distorted = np.clip(distorted, -2.5 * std, 2.5 * std)

    b, a = butter(4, 0.8, btype='low')
    distorted = lfilter(b, a, distorted)

    return distorted.astype(np.float32)


def make_advanced_replay_signal(lead_y, max_delay=40, rng=None):
    if rng is not None:
        delay = int(rng.integers(10, max_delay))
    else:
        delay = np.random.randint(10, max_delay)
    replayed = np.roll(lead_y, delay)
    replayed = apply_hardware_distortion(replayed, snr_db=_sample_snr_db(rng), rng=rng)
    return replayed

