import numpy as np
import torch
from scipy.signal import butter, filtfilt
from .config import STALE_MIN_GAP, DEVICE

FS_ACIMD = 200
LW = 2.0
WINDOW_SAMPLES = int(FS_ACIMD * LW)
N_WINDOWS = 3
CONTEXT_SAMPLES = WINDOW_SAMPLES * N_WINDOWS
WHT_LEN = 512


def acimd_preprocess(sig: np.ndarray, fs: int = FS_ACIMD) -> np.ndarray:
    b, a = butter(4, [0.5 / (fs / 2), 40.0 / (fs / 2)], btype="band")
    return filtfilt(b, a, sig)


def fwht(a: np.ndarray) -> np.ndarray:
    a = np.array(a, dtype=np.float64, copy=True)
    n = a.shape[-1]
    flat = a.reshape(-1, n)
    h = 1
    while h < n:
        flat = flat.reshape(-1, n // (2 * h), 2, h)
        x = flat[:, :, 0, :].copy(); y = flat[:, :, 1, :].copy()
        flat[:, :, 0, :] = x + y; flat[:, :, 1, :] = x - y
        flat = flat.reshape(-1, n)
        h *= 2
    flat /= np.sqrt(n)
    return flat.reshape(a.shape)


def dynamic_quantize(coeffs: np.ndarray, levels: int = 256) -> np.ndarray:
    flat = coeffs.reshape(-1, coeffs.shape[-1])
    cmin = flat.min(axis=1, keepdims=True); cmax = flat.max(axis=1, keepdims=True)
    span = np.where((cmax - cmin) == 0, 1.0, cmax - cmin)
    q = np.round((flat - cmin) / span * (levels - 1))
    return q.reshape(coeffs.shape)


def acimd_stacked_score(x_ctx: np.ndarray, y_ctx: np.ndarray) -> float:
    if len(x_ctx) < CONTEXT_SAMPLES or len(y_ctx) < CONTEXT_SAMPLES:
        return 0.0
    cx = acimd_preprocess(x_ctx); cy = acimd_preprocess(y_ctx)
    wx = cx[:CONTEXT_SAMPLES].reshape(N_WINDOWS, WINDOW_SAMPLES)
    wy = cy[:CONTEXT_SAMPLES].reshape(N_WINDOWS, WINDOW_SAMPLES)
    pad = WHT_LEN - WINDOW_SAMPLES
    wx_p = np.pad(wx, ((0, 0), (0, pad)))
    wy_p = np.pad(wy, ((0, 0), (0, pad)))
    qx = dynamic_quantize(fwht(wx_p)).reshape(-1)
    qy = dynamic_quantize(fwht(wy_p)).reshape(-1)
    if np.std(qx) == 0 or np.std(qy) == 0:
        return 0.0
    return abs(float(np.corrcoef(qx, qy)[0, 1]))


def _cnn_score(distance_head, x_win, y_win, device):
    t = torch.from_numpy(np.stack([x_win, y_win], axis=0).astype(np.float32)).unsqueeze(0).to(device)
    with torch.no_grad():
        p_attack = torch.sigmoid(distance_head(t)).item()
    return 1.0 - p_attack

def build_trials(val_users, context_samples, stale_min_gap, n_trials_per_subject=10, seed=7):
    rng = np.random.default_rng(seed)
    trials = {"genuine": [], "replay": [], "impersonation": [], "random": []}

    def valid_starts(u):
        n = min(len(u["x_lead"]), len(u["y_lead"]))
        return list(range(0, n - context_samples + 1, context_samples))

    for i, u in enumerate(val_users):
        starts = valid_starts(u)
        if len(starts) < 2:
            continue
        for _ in range(n_trials_per_subject):
            eligible = [s for s in starts if any(p + context_samples <= s and s - p >= stale_min_gap for p in starts)]
            if not eligible:
                continue
            s_cur = int(rng.choice(eligible))
            x_cur = u["x_lead"][s_cur:s_cur + context_samples]
            y_cur = u["y_lead"][s_cur:s_cur + context_samples]
            if len(x_cur) != context_samples or len(y_cur) != context_samples:
                continue

            trials["genuine"].append((x_cur, y_cur))

            prev_candidates = [s for s in starts if s + context_samples <= s_cur and s_cur - s >= stale_min_gap]
            s_prev = prev_candidates[int(rng.integers(0, len(prev_candidates)))]
            x_prev = u["x_lead"][s_prev:s_prev + context_samples]
            if len(x_prev) == context_samples:
                trials["replay"].append((x_cur, x_prev))

            other = val_users[(i + 1 + int(rng.integers(0, len(val_users) - 1))) % len(val_users)]
            other_starts = valid_starts(other)
            if other_starts:
                s_other = other_starts[int(rng.integers(0, len(other_starts)))]
                y_other = other["y_lead"][s_other:s_other + context_samples]
                if len(y_other) == context_samples:
                    trials["impersonation"].append((x_cur, y_other))

            noise = (rng.standard_normal(context_samples) * (np.std(x_cur) + 1e-8)).astype(np.float32)
            trials["random"].append((x_cur, noise))

    return trials


def score_all(distance_head, trials, device, window_samples=WINDOW_SAMPLES):
    distance_head.eval()
    scores = {"cnn": {}, "acimd": {}}
    for key, pairs in trials.items():
        cnn_s, acimd_s = [], []
        for x_ctx, y_ctx in pairs:
            cnn_s.append(_cnn_score(distance_head, x_ctx[:window_samples], y_ctx[:window_samples], device))
            acimd_s.append(acimd_stacked_score(x_ctx, y_ctx))
        scores["cnn"][key] = np.array(cnn_s)
        scores["acimd"][key] = np.array(acimd_s)
    return scores


def closest_threshold_for_target_acc(genuine_scores, target_acc_pct, n_points=200):
    finite = genuine_scores[np.isfinite(genuine_scores)]
    if not len(finite):
        raise ValueError("No genuine calibration trials")
    lo, hi = np.percentile(np.abs(finite), [1, 99])
    grid = np.linspace(lo, hi, n_points)
    accs = np.array([100.0 * np.mean(np.abs(finite) >= t) for t in grid])
    idx = np.argmin(np.abs(accs - target_acc_pct))
    return grid[idx], accs[idx]


def build_acimd_fair_table(distance_head, val_users, test_users, device=DEVICE, seed=7):
    val = score_all(distance_head, build_trials(val_users, CONTEXT_SAMPLES, STALE_MIN_GAP, seed=seed), device)
    test = score_all(distance_head, build_trials(test_users, CONTEXT_SAMPLES, STALE_MIN_GAP, seed=seed+1), device)
    rows = []
    for method in ('cnn', 'acimd'):
        for label, target in [('A', 92.92), ('B', 89.41), ('C', 86.67), ('D', 83.88)]:
            thr, achieved = closest_threshold_for_target_acc(val[method]['genuine'], target)
            row = dict(config=label, method=method, target_genuine_acceptance_pct=target,
                       threshold=float(thr), validation_acceptance_pct=float(achieved))
            for key, name in [('genuine','test_acceptance_pct'), ('replay','AR_pct'),
                              ('impersonation','AI_pct'), ('random','AG_pct')]:
                values = test[method][key]
                if not len(values):
                    raise ValueError(f'No ACIMD test trials: {key}')
                row[name] = float(100*np.mean(values >= thr))
                row[key+'_n'] = int(len(values))
            rows.append(row)
    return rows
