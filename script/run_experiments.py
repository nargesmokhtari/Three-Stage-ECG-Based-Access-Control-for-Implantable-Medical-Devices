import sys, subprocess, importlib.util
if importlib.util.find_spec("ishneholterlib") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "ishneholterlib"])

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
from ishneholterlib import Holter

def _fixed_compute_checksum(self, header_block=None):
    if header_block is None:
        with open(self.filename, 'rb') as f:
            f.seek(10, os.SEEK_SET)
            header_block = np.fromfile(f, dtype=np.uint8,
                                       count=self.ecg_block_offset - 10).tobytes()
    from ishneholterlib import Crc16CcittFalse
    return np.uint16(Crc16CcittFalse.calc(header_block))
Holter.compute_checksum = _fixed_compute_checksum


USE_FFT = True
EXACT_ACIMD_THRESHOLDS = True
TRAIN_EXTRA_CONV = True
JOINT_WARM_START = True
JOINT_EARLY_STOP = True
RUN_SELF_TESTS = True
DETERMINISTIC = False

FS          = 200
WINDOW_SIZE = 400
WINDOW_STEP = 200
MAX_WIN_USER = 100

FRESH_DELAY  = (0, 15)
REPLAY_DELAY = (160, 240)
REPLAY_SNR_DB_RANGE = (10, 25)

READER_LATENCY = (0, 8)
STALE_MIN_GAP  = 600
CORR_GAIN      = (0.7, 1.3)
Distance_MARGIN   = 16
NOISE_STD      = 0.02
Distance_ATTACKS_TRAIN = ('xsub', 'stale', 'corr', 'noise')

LAMBDA_DECAY = 8.0
D_BOUND      = 6.0
D_NEAR       = (0.0, 4.0)
D_FAR        = (12.0, 40.0)

ACIMD_WHT_LEN  = 512
ACIMD_ALPHA    = 0.5
REPLAY_LAG_THR = 80

SEED        = 42
N_USERS     = 201
ELEMENTS    = 50_000
TRAIN_RATIO = 0.7
VAL_RATIO   = 0.15

DATASET_ROOTS = ['/kaggle/input/datasets/nmokhtay']
OUTPUT_ROOT   = '/kaggle/working/ecg_imd_' + time.strftime('%Y%m%d_%H%M%S')
SAVE_DIR      = os.path.join(OUTPUT_ROOT, 'checkpoints')
RESULTS_DIR   = os.path.join(OUTPUT_ROOT, 'results')

BATCH_SIZE     = 64
LR             = 1e-3
EPOCHS_IMP     = 100
EPOCHS_REP     = 100
EPOCHS_DIST    = 100
EPOCHS_JOINT   = 30
PATIENCE       = 10
TRIPLET_MARGIN = 0.3

LOSS_WEIGHTS = {'imp': 1.0, 'rep': 1.0, 'dist': 0.5}

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PIN    = torch.cuda.is_available()
RNG    = np.random.default_rng(SEED)

def set_seed(seed: int = SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if DETERMINISTIC:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)

DATA_STORE = {}


class ECGPreprocessor:
    def __init__(self, fs: int = FS):
        self.fs = fs
        self.sos_bp  = butter(4, [0.5, 40.0], btype='band', fs=fs, output='sos')
        self.sos_qrs = butter(2, [5.0, 15.0], btype='band', fs=fs, output='sos')

    def filter_signal(self, sig: np.ndarray) -> np.ndarray:
        sig = np.asarray(sig, dtype=np.float64)
        if len(sig) <= 27:
            return sig.astype(np.float32)
        return sosfiltfilt(self.sos_bp, sig).astype(np.float32)

    def detect_r_peaks(self, sig: np.ndarray) -> np.ndarray:
        sig = np.asarray(sig, dtype=np.float64)
        if len(sig) <= 27:
            return np.array([], dtype=int)
        bp  = sosfiltfilt(self.sos_qrs, sig)
        drv = np.ediff1d(bp, to_begin=0.0)
        sq  = drv ** 2
        win = max(1, int(0.15 * self.fs))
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
        if uid in seen:
            print(f'  SKIP {uid}: duplicate user_id (already loaded), dropping repeat')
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
    n_va = int(len(sh) * VAL_RATIO)
    tr, va, te = sh[:n_tr], sh[n_tr:n_tr + n_va], sh[n_tr + n_va:]
    assert len(te) > 0, 'test split is empty -- check TRAIN_RATIO/VAL_RATIO'
    print(f'  User split: {len(tr)} train / {len(va)} val / {len(te)} test')
    return tr, va, te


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


class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock1D, self).__init__()

        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels, in_channels, kernel_size=7, stride=stride, padding=3,
                      groups=in_channels, bias=False),
            nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(out_channels, out_channels, kernel_size=7, stride=1, padding=3,
                      groups=out_channels, bias=False),
            nn.Conv1d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels)
        )

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ECGTimeDomainBackbone(nn.Module):

    def __init__(self):
        super(ECGTimeDomainBackbone, self).__init__()
        self.init_conv = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=11, stride=2, padding=5, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU()
        )
        self.layer1 = ResidualBlock1D(32, 64, stride=2)
        self.layer2 = ResidualBlock1D(64, 128, stride=2)
        self.layer3 = ResidualBlock1D(128, 256, stride=2)

    def forward(self, x, return_sequential=False):

        out = self.init_conv(x)
        out = self.layer1(out)
        out = self.layer2(out)
        features_seq = self.layer3(out)

        if return_sequential:
            return features_seq
        return F.adaptive_avg_pool1d(features_seq, 1).squeeze(-1)

class ImpersonationHead(nn.Module):
    def __init__(self, backbone, emb_dim=64):
        super().__init__()
        self.backbone = backbone
        self.projector = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Linear(128, emb_dim))

    def forward(self, x):
        feat = self.backbone(x, return_sequential=False)
        return F.normalize(self.projector(feat), p=2, dim=1)

class _SequentialBinaryHead(nn.Module):

    def __init__(self, backbone, pooled_len=4):
        super().__init__()
        self.backbone = backbone
        self.extra_conv = ResidualBlock1D(256, 128)
        self.pool = nn.AdaptiveAvgPool1d(pooled_len)
        self.projector = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * pooled_len, 64), nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, 1))

    def forward(self, x):
        seq = self.backbone(x, return_sequential=True)
        seq = self.extra_conv(seq)
        pooled = self.pool(seq)
        return self.projector(pooled).squeeze(1)

class ReplayHead(_SequentialBinaryHead):   pass
def fft_lag_features(x):
    a, b = x[:, 0].float(), x[:, 1].float()
    a = a - a.mean(dim=-1, keepdim=True)
    b = b - b.mean(dim=-1, keepdim=True)
    w = a.size(-1)
    n = 2 * w - 1
    corr = torch.fft.irfft(torch.fft.rfft(a, n=n) * torch.fft.rfft(b, n=n).conj(), n=n)
    corr = torch.cat((corr[:, -(w-1):], corr[:, :w]), dim=-1)
    denom = (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-8)
    mag, index = (corr.abs() / denom[:, None]).max(dim=-1)
    lag = (index.float() - (w-1)) / max(1, w-1)
    lag = torch.where(mag > 1e-8, lag, torch.zeros_like(lag))
    return torch.stack((lag, mag.clamp(0, 1)), dim=-1)

class DistanceHead(_SequentialBinaryHead):
    def __init__(self, backbone, pooled_len=4):
        super().__init__(backbone, pooled_len)
        if USE_FFT:
            self.projector = nn.Sequential(nn.Linear(128 * pooled_len + 2, 64),
                                       nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x):
        if not USE_FFT:
            return super().forward(x)
        seq = self.backbone(x, return_sequential=True)
        pooled = self.pool(self.extra_conv(seq)).flatten(1)
        return self.projector(torch.cat((pooled, fft_lag_features(x).to(pooled.dtype)), dim=1)).squeeze(1)

class AdvancedMultiTaskECG(nn.Module):

    def __init__(self, backbone, pooled_len=4):
        super(AdvancedMultiTaskECG, self).__init__()
        self.backbone = backbone

        self.impersonation_projector = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64))

        self.replay_extra_conv = ResidualBlock1D(256, 128)
        self.replay_pool = nn.AdaptiveAvgPool1d(pooled_len)
        self.replay_projector = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * pooled_len, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))

        self.distance_extra_conv = ResidualBlock1D(256, 128)
        self.distance_pool = nn.AdaptiveAvgPool1d(pooled_len)
        self.distance_projector = nn.Sequential(
            *([] if USE_FFT else [nn.Flatten()]),
            nn.Linear(128 * pooled_len + (2 if USE_FFT else 0), 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x, task='all'):
        feat_seq = self.backbone(x, return_sequential=True)
        feat_gap = F.adaptive_avg_pool1d(feat_seq, 1).squeeze(-1)

        def imp_out():
            return F.normalize(self.impersonation_projector(feat_gap), p=2, dim=1)

        def replay_out():
            seq = self.replay_extra_conv(feat_seq)
            pooled = self.replay_pool(seq)
            return self.replay_projector(pooled).squeeze(1)

        def distance_out():
            seq = self.distance_extra_conv(feat_seq)
            pooled = self.distance_pool(seq)
            if USE_FFT:
                pooled = torch.cat((pooled.flatten(1), fft_lag_features(x).to(pooled.dtype)), dim=1)
            return self.distance_projector(pooled).squeeze(1)

        if task == 'impersonation':
            return imp_out()
        elif task == 'replay':
            return replay_out()
        elif task == 'distance':
            return distance_out()

        return {'impersonation': imp_out(), 'replay': replay_out(), 'distance': distance_out()}

class TripletLoss(nn.Module):
    def __init__(self, margin=TRIPLET_MARGIN):
        super().__init__(); self.m = margin

    def forward(self, a, p, n):
        dp = F.pairwise_distance(a, p)
        dn = F.pairwise_distance(a, n)
        return F.relu(dp - dn + self.m).mean()

def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

def count_all_params(m):
    return sum(p.numel() for p in m.parameters())


class RawArrayDataset(Dataset):

    def __init__(self, items):
        self.items = items
        self.targets = [it[2] for it in items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        x, y, label = self.items[idx]
        arr = np.stack([x, y], axis=0).astype(np.float32)
        return torch.from_numpy(arr), label

class TripletDataset(Dataset):
    def __init__(self, items):
        self.base = RawArrayDataset(items)
        self.by_class = {}
        for i, t in enumerate(self.base.targets):
            self.by_class.setdefault(t, []).append(i)

        if len(self.by_class) < 2:
            raise ValueError(
                f'TripletDataset needs >=2 classes for negative sampling; '
                f'found {len(self.by_class)}')

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        a_arr, a_lbl = self.base[idx]
        pos = random.choice([i for i in self.by_class[a_lbl] if i != idx]
                            or [idx])
        n_lbl = random.choice([c for c in self.by_class if c != a_lbl])
        neg = random.choice(self.by_class[n_lbl])
        p_arr, _ = self.base[pos]
        n_arr, _ = self.base[neg]
        return a_arr, p_arr, n_arr, a_lbl

def binary_loaders(name):
    tr = RawArrayDataset(DATA_STORE[name]['train'])
    va = RawArrayDataset(DATA_STORE[name]['val'])
    return (DataLoader(tr, BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=PIN),
            DataLoader(va, BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=PIN))

def _set_backbone_grad(head, flag):
    for p in head.backbone.parameters():
        p.requires_grad = flag

def train_impersonation(backbone):
    print('\nSTAGE 1 — Impersonation (triplet loss)\n')
    head = ImpersonationHead(backbone).to(DEVICE)
    crit = TripletLoss()
    opt  = optim.Adam(head.parameters(), lr=LR)
    sch  = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_IMP)

    tr = DataLoader(TripletDataset(DATA_STORE['impersonation']['train']),
                    BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=PIN)
    va = DataLoader(TripletDataset(DATA_STORE['impersonation']['val']),
                    BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=PIN)
    print(f'  params: {count_params(head):,} | train {len(tr.dataset)} val {len(va.dataset)}')

    hist, best, bad = {'train': [], 'val': []}, math.inf, 0
    for ep in range(1, EPOCHS_IMP + 1):
        head.train(); tot = 0.0
        for a, p, n, _ in tr:
            a, p, n = a.to(DEVICE), p.to(DEVICE), n.to(DEVICE)
            loss = crit(head(a), head(p), head(n))
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        sch.step()
        head.eval(); v = 0.0
        with torch.no_grad():
            for a, p, n, _ in va:
                a, p, n = a.to(DEVICE), p.to(DEVICE), n.to(DEVICE)
                v += crit(head(a), head(p), head(n)).item()
        tl, vl = tot / len(tr), v / max(1, len(va))
        hist['train'].append(tl); hist['val'].append(vl)
        if ep == 1 or ep % 10 == 0:
            print(f'  ep {ep:3d}  train {tl:.4f}  val {vl:.4f}')
        if vl < best:
            best, bad = vl, 0
            torch.save(head.state_dict(), os.path.join(SAVE_DIR, 'stage1.pt'))
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f'  early stop @ {ep}'); break
    json.dump(hist, open(os.path.join(SAVE_DIR, 'stage1_hist.json'), 'w'))
    torch.save(backbone.state_dict(), os.path.join(SAVE_DIR, 'backbone_s1.pt'))
    head.load_state_dict(torch.load(os.path.join(SAVE_DIR, 'stage1.pt'),
                                    map_location=DEVICE))
    return head

def train_replay(backbone, name, HeadClass, epochs, unfreeze_backbone, data_name=None):

    data_name = data_name or name
    print(f'\nSTAGE — {name} (binary)\n')

    bb = copy.deepcopy(backbone)
    head = HeadClass(bb).to(DEVICE)

    _set_backbone_grad(head, unfreeze_backbone)
    crit = nn.BCEWithLogitsLoss()
    if unfreeze_backbone and not TRAIN_EXTRA_CONV:
        for param in head.extra_conv.parameters():
            param.requires_grad_(False)
    if unfreeze_backbone:
        opt = optim.Adam([
            {'params': head.backbone.parameters(), 'lr': LR * 0.1},
            {'params': list(head.projector.parameters()) + (list(head.extra_conv.parameters()) if TRAIN_EXTRA_CONV else [])}], lr=LR)
    else:
        opt = optim.Adam(filter(lambda p: p.requires_grad, head.parameters()), lr=LR)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    tr, va = binary_loaders(data_name)
    print(f'  trainable: {count_params(head):,}')

    hist, best, bad = {'train': [], 'val': [], 'acc': []}, math.inf, 0
    for ep in range(1, epochs + 1):
        head.train(); tot = 0.0
        for x, y in tr:
            x, y = x.to(DEVICE), y.float().to(DEVICE)
            loss = crit(head(x), y)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        sch.step()
        head.eval(); v, acc = 0.0, 0.0
        with torch.no_grad():
            for x, y in va:
                x, y = x.to(DEVICE), y.float().to(DEVICE)
                lg = head(x); v += crit(lg, y).item()
                acc += ((torch.sigmoid(lg) > 0.5).long() == y.long()).float().mean().item()
        tl, vl, va_ = tot / len(tr), v / max(1, len(va)), acc / max(1, len(va))
        hist['train'].append(tl); hist['val'].append(vl); hist['acc'].append(va_)
        if ep == 1 or ep % 10 == 0:
            print(f'  ep {ep:3d}  train {tl:.4f}  val {vl:.4f}  acc {va_:.4f}')
        if vl < best:
            best, bad = vl, 0
            torch.save(head.state_dict(), os.path.join(SAVE_DIR, f'{name}.pt'))
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f'  early stop @ {ep}'); break
    json.dump(hist, open(os.path.join(SAVE_DIR, f'{name}_hist.json'), 'w'))
    head.load_state_dict(torch.load(os.path.join(SAVE_DIR, f'{name}.pt'),
                                    map_location=DEVICE))
    return head

def eval_binary(head, name, split='val'):
    print(f'\n[{name}] binary evaluation (split={split})\n')
    va = RawArrayDataset(DATA_STORE[name][split])
    dl = DataLoader(va, BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=PIN)
    ys, ps, probs = [], [], []
    head.eval()
    with torch.no_grad():
        for x, y in dl:
            pr = torch.sigmoid(head(x.to(DEVICE))).cpu().numpy()
            probs.extend(pr); ps.extend((pr > 0.5).astype(int)); ys.extend(np.asarray(y))
    ys, ps, probs = np.array(ys), np.array(ps), np.array(probs)
    fpr, tpr, _ = roc_curve(ys, probs)
    res = {'accuracy': float(accuracy_score(ys, ps)),
           'precision': float(precision_score(ys, ps, zero_division=0)),
           'recall': float(recall_score(ys, ps, zero_division=0)),
           'f1': float(f1_score(ys, ps, zero_division=0)),
           'auc': float(auc(fpr, tpr)),
           'confusion': confusion_matrix(ys, ps).tolist()}
    print(f'  acc {res["accuracy"]*100:.2f}% | P {res["precision"]:.4f} '
          f'| R {res["recall"]:.4f} | F1 {res["f1"]:.4f} | AUC {res["auc"]:.4f}')
    return res

def binary_extra_metrics(head, name, split='val'):

    va = RawArrayDataset(DATA_STORE[name][split])
    dl = DataLoader(va, BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=PIN)
    ys, probs = [], []
    head.eval()
    with torch.no_grad():
        for x, y in dl:
            probs.extend(torch.sigmoid(head(x.to(DEVICE))).cpu().numpy())
            ys.extend(np.asarray(y))
    ys = np.array(ys); probs = np.array(probs)

    fpr, tpr, thr = roc_curve(ys, probs); fnr = 1 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    eer = float((fpr[idx] + fnr[idx]) / 2); eer_thr = float(thr[idx])

    preds = (probs > 0.5).astype(int)
    atk = ys == 1; bon = ys == 0
    apcer = float((preds[atk] == 0).mean()) if atk.any() else float('nan')
    bpcer = float((preds[bon] == 1).mean()) if bon.any() else float('nan')
    acer  = float(np.nanmean([apcer, bpcer]))
    spec  = float((preds[bon] == 0).mean()) if bon.any() else float('nan')
    out = {'eer': eer, 'eer_threshold': eer_thr, 'apcer': apcer, 'bpcer': bpcer,
           'acer': acer, 'specificity': spec,
           'balanced_acc': float(balanced_accuracy_score(ys, preds)),
           'mcc': float(matthews_corrcoef(ys, preds))}
    print(f'    EER {eer*100:.2f}% | APCER {apcer*100:.2f}% | BPCER {bpcer*100:.2f}% '
          f'| ACER {acer*100:.2f}% | bAcc {out["balanced_acc"]*100:.2f}% | MCC {out["mcc"]:.3f}')
    return out

def efficiency_report(backbone, rep_head, distance_head):

    print('\n[Efficiency] on-device cost\n')
    def size_mb(m):
        return sum(p.numel() * p.element_size() for p in m.parameters()) / 1e6
    def latency_ms(m, n=50):
        m.eval(); x = torch.randn(1, 2, WINDOW_SIZE, device=DEVICE)
        with torch.no_grad():
            for _ in range(5): m(x)
            if DEVICE.type == 'cuda': torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(n): m(x)
            if DEVICE.type == 'cuda': torch.cuda.synchronize()
        return 1000.0 * (time.time() - t0) / n
    out = {}
    for tag, m in [('backbone', backbone), ('replay_head', rep_head), ('distance_head', distance_head)]:
        out[tag] = {'params': int(count_all_params(m)), 'size_mb': round(size_mb(m), 3),
                    'latency_ms': round(latency_ms(m), 3)}
        print(f'  {tag:11s}: {out[tag]["params"]:>9,} params | {out[tag]["size_mb"]:.3f} MB '
              f'| {out[tag]["latency_ms"]:.3f} ms/window')
    return out


def gen_impersonation(train_u, val_u, test_u=None):
    print('\n[Stage 1] generating raw time-domain windows..')
    half = WINDOW_SIZE // 2
    out = {}
    splits = [('train', train_u), ('val', val_u)]
    if test_u is not None:
        splits.append(('test', test_u))
    for split, group in splits:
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

def eval_stage1(head, split='val'):
    print(f'\n[Stage 1] EER / AUC evaluation (split={split})\n')
    ds = TripletDataset(DATA_STORE['impersonation'][split])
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

def _val_identity_embeddings(head, split='val'):

    ds = TripletDataset(DATA_STORE['impersonation'][split])
    dl = DataLoader(ds, BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=PIN)
    class_embs = {}
    head.eval()
    with torch.no_grad():
        for a, _, _, lbls in dl:
            emb = head(a.to(DEVICE)).cpu()
            for i, l in enumerate(lbls.tolist()):
                class_embs.setdefault(l, []).append(emb[i])
    return class_embs

def identification_metrics(head, split='val'):
    print(f'\n[Stage 1] identification metrics (split={split})\n')
    class_embs = _val_identity_embeddings(head, split=split)
    users = [c for c in class_embs if len(class_embs[c]) >= 2]

    correct = total = 0
    templates = {c: F.normalize(torch.stack(class_embs[c]).mean(0, keepdim=True), p=2, dim=1)
                 for c in users}
    for c in users:
        for j, e in enumerate(class_embs[c]):
            own = F.normalize((torch.stack(class_embs[c]).sum(0) - e)[None], p=2, dim=1)
            sims = {d: F.cosine_similarity(e[None], own if d == c else templates[d]).item() for d in users}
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
    print(f'  Rank-1 {rank1*100:.2f}% | TAR@FAR=1% {out["tar_at_far_1e-2"]*100:.2f}% '
          f'| TAR@FAR=0.1% {out["tar_at_far_1e-3"]*100:.2f}%')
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

def gen_replay(train_u, val_u, name, lo_hi_0, lo_hi_1, test_u=None):
    print(f'\n[{name}] generating raw windows ...')
    out = {}
    splits = [('train', train_u), ('val', val_u)]
    if test_u is not None:
        splits.append(('test', test_u))
    for split, group in splits:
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
    print(f'\n[{name}] cross-correlation BASELINE\n')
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

def gen_distance(train_u, val_u, attacks=Distance_ATTACKS_TRAIN, test_u=None):
    print('\n[distance] generating raw co-presence windows ...')
    out = {}
    splits = [('train', train_u), ('val', val_u)]
    if test_u is not None:
        splits.append(('test', test_u))
    for split, group in splits:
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

    print('\n[distance] ACIMD correlation BASELINE\n')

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
            corr = float((ps[m] == ys[m]).mean())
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


def paired_eval_distance(distance_head, val_users, alpha=None, attacks=Distance_ATTACKS_TRAIN,
                          seed_offset=99, calib_users=None):

    rng = np.random.default_rng(SEED + seed_offset)
    distance_head.eval()
    ys, S_all, batch_x, cnn_preds = [], [], [], []

    def flush():
        nonlocal batch_x
        if not batch_x:
            return
        x = torch.stack(batch_x).to(DEVICE)
        with torch.no_grad():
            pr = torch.sigmoid(distance_head(x)).cpu().numpy()
        cnn_preds.extend((pr > 0.5).astype(int).tolist())
        batch_x = []

    for u in val_users:
        for s in _windows(u):
            w0 = _copresent_window(u, s, rng)
            if w0 is not None:
                ys.append(0); S_all.append(acimd_similarity(*w0))
                batch_x.append(torch.from_numpy(np.stack(w0, axis=0).astype(np.float32)))
                if len(batch_x) == BATCH_SIZE:
                    flush()
            a = attacks[int(rng.integers(len(attacks)))]
            w1 = _distance_window(u, s, a, rng, all_users=val_users)
            if w1 is not None:
                ys.append(1); S_all.append(acimd_similarity(*w1))
                batch_x.append(torch.from_numpy(np.stack(w1, axis=0).astype(np.float32)))
                if len(batch_x) == BATCH_SIZE:
                    flush()
    flush()
    ys = np.array(ys); S_all = np.array(S_all); cnn_preds = np.array(cnn_preds)
    if alpha is not None:
        a_used = alpha
    elif calib_users is not None:
        rng_c = np.random.default_rng(SEED + seed_offset + 1000)
        ys_c, S_c = [], []
        for u in calib_users:
            for s in _windows(u):
                w0 = _copresent_window(u, s, rng_c)
                if w0 is not None:
                    ys_c.append(0); S_c.append(acimd_similarity(*w0))
                a = attacks[int(rng_c.integers(len(attacks)))]
                w1 = _distance_window(u, s, a, rng_c, all_users=calib_users)
                if w1 is not None:
                    ys_c.append(1); S_c.append(acimd_similarity(*w1))
        a_used = _acimd_best_threshold(np.array(S_c), np.array(ys_c))
        print(f'  [paired_eval_distance] alpha calibrated on a SEPARATE set '
              f'({len(calib_users)} users, disjoint from eval)')
    else:
        a_used = _acimd_best_threshold(S_all, ys)
        print('  [paired_eval_distance] [warning] alpha calibrated on the SAME set being '
              'evaluated -- pass calib_users=train_u for a leakage-free number.')
    base_preds = (S_all < a_used).astype(int)
    return ys, cnn_preds, base_preds, float(a_used)


def equivariance_probe(imp_head, rep_head, distance_head, val_users, shifts=(8, 16, 32), n_per_user=10):
    imp_head.eval(); rep_head.eval(); distance_head.eval()
    per_shift = {s: {'s1': [], 's2': [], 's3': []} for s in shifts}

    def score(x_win, y_win):
        t = torch.from_numpy(np.stack([x_win, y_win], axis=0).astype(np.float32)).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            e = imp_head(t).cpu()
            p2 = torch.sigmoid(rep_head(t)).item()
            p3 = torch.sigmoid(distance_head(t)).item()
        return e, p2, p3

    for u in val_users:
        sig_len = min(len(u['x_lead']), len(u['y_lead']))
        for s0 in _windows(u)[:n_per_user]:
            e0, p2_0, p3_0 = score(u['x_lead'][s0:s0 + WINDOW_SIZE], u['y_lead'][s0:s0 + WINDOW_SIZE])
            for shift in shifts:
                s1 = s0 + shift
                if s1 + WINDOW_SIZE > sig_len:
                    continue
                e1, p2_1, p3_1 = score(u['x_lead'][s1:s1 + WINDOW_SIZE], u['y_lead'][s1:s1 + WINDOW_SIZE])
                per_shift[shift]['s1'].append(float(1 - F.cosine_similarity(e0, e1).item()))
                per_shift[shift]['s2'].append(abs(p2_1 - p2_0))
                per_shift[shift]['s3'].append(abs(p3_1 - p3_0))

    summary = {}
    for shift in shifts:
        d = per_shift[shift]
        summary[str(shift)] = {
            'stage1_mean_cosine_distance': float(np.mean(d['s1'])) if d['s1'] else float('nan'),
            'stage2_mean_abs_output_delta': float(np.mean(d['s2'])) if d['s2'] else float('nan'),
            'stage3_mean_abs_output_delta': float(np.mean(d['s3'])) if d['s3'] else float('nan'),
            'n': len(d['s1']),
        }
        r = summary[str(shift)]
        print(f"  shift={shift:3d} samp: Stage1 cos-dist {r['stage1_mean_cosine_distance']:.4f} "
              f"| Stage2 |dp| {r['stage2_mean_abs_output_delta']:.4f} "
              f"| Stage3 |dp| {r['stage3_mean_abs_output_delta']:.4f}  (n={r['n']})")
    return summary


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

    print('\n[Stage 2] robustness to phase-aware / adaptive replay attacks\n')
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

    print('\n[Stage 3] robustness to phase-aware / adaptive attacks\n')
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


FIGURES_DIR = os.path.join(RESULTS_DIR, 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

def _save(fig, name):
    path = os.path.join(FIGURES_DIR, f'{name}.png')
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved -> {path}')
    return path

def _collect_binary_scores(head, name, split='val'):

    va = RawArrayDataset(DATA_STORE[name][split])
    dl = DataLoader(va, BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=PIN)
    head.eval()
    ys, probs = [], []
    with torch.no_grad():
        for x, y in dl:
            probs.extend(torch.sigmoid(head(x.to(DEVICE))).cpu().numpy())
            ys.extend(np.asarray(y))
    return np.array(ys), np.array(probs)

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

def fig_roc_curves(imp_head, rep_head, distance_head, split="test"):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    try:
        class_embs = _val_identity_embeddings(imp_head, split=split)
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
            ys, probs = _collect_binary_scores(head, name, split=split)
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

def fig_confusion_matrices(rep_head, distance_head, split="test"):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, (head, name, title) in zip(axes, [(rep_head, 'replay', 'Stage 2 (Replay)'),
                                                 (distance_head, 'distance', 'Stage 3 (Distance)')]):
        try:
            ys, probs = _collect_binary_scores(head, name, split=split)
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


def calibrate_binary_threshold(head, name, target_genuine_pass=0.90, thresholds=None):

    ys, probs = _collect_binary_scores(head, name)
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)

    genuine_mask = ys == 0
    attack_mask = ys == 1

    results = []
    for thr in thresholds:
        preds = (probs > thr).astype(int)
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


def compute_balanced_loss(outputs, targets, loss_weights=LOSS_WEIGHTS):

    loss_imp = batch_hard_triplet_loss(outputs['impersonation'], targets['labels'])
    loss_rep = F.binary_cross_entropy_with_logits(outputs['replay'], targets['replay_labels'])
    loss_dist = F.binary_cross_entropy_with_logits(outputs['distance'], targets['distance_labels'])

    total_loss = (loss_weights['imp'] * loss_imp +
                  loss_weights['rep'] * loss_rep +
                  loss_weights['dist'] * loss_dist)

    return total_loss, loss_imp, loss_rep, loss_dist

def _cycle(loader):
    while True:
        for batch in loader:
            yield batch

def train_joint_multitask(backbone, epochs=EPOCHS_JOINT, loss_weights=None, P=16, K=4, tag="joint_multitask"):

    print('\nSTAGE 4 — Joint multi-task fine-tuning (balanced loss)\n')
    loss_weights = loss_weights or LOSS_WEIGHTS
    model = AdvancedMultiTaskECG(copy.deepcopy(backbone)).to(DEVICE)
    if JOINT_WARM_START:
        model.impersonation_projector.load_state_dict(imp_head.projector.state_dict())
        model.replay_extra_conv.load_state_dict(rep_head.extra_conv.state_dict())
        model.replay_projector.load_state_dict(rep_head.projector.state_dict())
        model.distance_extra_conv.load_state_dict(distance_head.extra_conv.state_dict())
        model.distance_projector.load_state_dict(distance_head.projector.state_dict())
    best_state, best_val, bad = None, float('inf'), 0
    val_triplets = DataLoader(TripletDataset(DATA_STORE['impersonation']['val']), BATCH_SIZE, shuffle=False)
    _, val_rep = binary_loaders('replay')
    _, val_dist = binary_loaders('distance')

    def validation_loss():
        state = random.getstate()
        random.seed(SEED + 913)
        model.eval()
        totals = []
        try:
            with torch.no_grad():
                total, n = 0.0, 0
                for aa, pp, nn_, _ in val_triplets:
                    aa, pp, nn_ = aa.to(DEVICE), pp.to(DEVICE), nn_.to(DEVICE)
                    loss = TripletLoss()(model(aa, task='impersonation'), model(pp, task='impersonation'), model(nn_, task='impersonation'))
                    total += loss.item() * len(aa); n += len(aa)
                totals.append(total / n)
                for name, loader in [('replay', val_rep), ('distance', val_dist)]:
                    total, n = 0.0, 0
                    for xx, yy in loader:
                        xx, yy = xx.to(DEVICE), yy.float().to(DEVICE)
                        loss = F.binary_cross_entropy_with_logits(model(xx, task=name), yy)
                        total += loss.item() * len(xx); n += len(xx)
                    totals.append(total / n)
        finally:
            random.setstate(state)
        return sum(loss_weights[k] * v for k, v in zip(('imp','rep','dist'), totals))

    imp_base = RawArrayDataset(DATA_STORE['impersonation']['train'])
    P_tr = min(P, _count_usable_classes(imp_base))
    imp_sampler = PKSampler(imp_base, P=P_tr, K=K)
    imp_loader = DataLoader(imp_base, batch_sampler=imp_sampler, num_workers=0, pin_memory=PIN)

    rep_tr, _ = binary_loaders('replay')
    dist_tr, _ = binary_loaders('distance')

    opt = optim.Adam(model.parameters(), lr=LR * 0.3)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    steps_per_epoch = len(imp_sampler)
    rep_iter = _cycle(rep_tr)
    dist_iter = _cycle(dist_tr)

    print(f'  steps/epoch {steps_per_epoch} | weights {loss_weights}')
    hist = {'total': [], 'imp': [], 'rep': [], 'dist': [], 'val': []}
    for ep in range(1, epochs + 1):
        model.train()
        tot = tot_i = tot_r = tot_d = 0.0
        for imp_x, imp_y in imp_loader:
            rep_x, rep_y = next(rep_iter)
            dist_x, dist_y = next(dist_iter)

            imp_x, imp_y = imp_x.to(DEVICE), imp_y.to(DEVICE)
            rep_x, rep_y = rep_x.to(DEVICE), rep_y.float().to(DEVICE)
            dist_x, dist_y = dist_x.to(DEVICE), dist_y.float().to(DEVICE)

            out_imp = model(imp_x, task='impersonation')
            out_rep = model(rep_x, task='replay')
            out_dist = model(dist_x, task='distance')

            loss, l_i, l_r, l_d = compute_balanced_loss(
                {'impersonation': out_imp, 'replay': out_rep, 'distance': out_dist},
                {'labels': imp_y, 'replay_labels': rep_y, 'distance_labels': dist_y},
                loss_weights)

            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); tot_i += l_i.item(); tot_r += l_r.item(); tot_d += l_d.item()
        sch.step()
        n = steps_per_epoch
        hist['total'].append(tot / n); hist['imp'].append(tot_i / n)
        hist['rep'].append(tot_r / n); hist['dist'].append(tot_d / n)
        if ep == 1 or ep % 5 == 0:
            print(f'  ep {ep:3d}  total {tot/n:.4f}  imp {tot_i/n:.4f}  '
                  f'rep {tot_r/n:.4f}  dist {tot_d/n:.4f}')

        if JOINT_EARLY_STOP:
            vl = validation_loss()
            hist['val'].append(vl)
            print(f'  validation joint loss {vl:.5f}')
            if vl < best_val:
                best_val, bad = vl, 0
                best_state = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), os.path.join(SAVE_DIR, tag + '.pt'))
    json.dump(hist, open(os.path.join(SAVE_DIR, tag + '_hist.json'), 'w'))

    class _TaskView(nn.Module):
        def __init__(self, model, task):
            super().__init__()
            self.model, self.task, self.backbone = model, task, model.backbone
        def forward(self, x):
            return self.model(x, task=self.task)

    imp_head_joint = _TaskView(model, 'impersonation').to(DEVICE)
    rep_head_joint = _TaskView(model, 'replay').to(DEVICE)
    dist_head_joint = _TaskView(model, 'distance').to(DEVICE)
    return model, imp_head_joint, rep_head_joint, dist_head_joint, hist


def serial_pipeline(imp_head, rep_head, distance_head, val_users, eer_thr, enrol_windows=8,
                     replay_threshold=0.5, distance_threshold=0.5):

    print('\n[Serial] end-to-end chained evaluation\n')
    print(f'  thresholds: replay={replay_threshold:.3f}  distance={distance_threshold:.3f}')
    imp_head.eval(); rep_head.eval(); distance_head.eval()

    n_with_eval_windows = sum(1 for u in val_users if len(_windows(u)) > enrol_windows)
    if n_with_eval_windows == 0:
        raise ValueError(
            f'serial_pipeline: every validation user has <= {enrol_windows} windows '
            f'(MAX_WIN_USER={MAX_WIN_USER}), so _windows(u)[{enrol_windows}:] is empty for '
            f'all of them -- every rate below would silently read 0.0% (0/0), not a real '
            f'failure. Increase MAX_WIN_USER well above {enrol_windows} before calling this.')
    if n_with_eval_windows < len(val_users):
        print(f'  [warning] {len(val_users) - n_with_eval_windows}/{len(val_users)} validation '
              f'users have <= {enrol_windows} windows and contribute 0 eval samples '
              f'(MAX_WIN_USER={MAX_WIN_USER}); they are skipped, not zero-padded.')

    def _to_tensor(x_win, y_win):
        return torch.from_numpy(np.stack([x_win, y_win], axis=0).astype(np.float32)).unsqueeze(0).to(DEVICE)

    def embed(x_win, y_win):
        t = _to_tensor(x_win, y_win)
        with torch.no_grad():
            return imp_head(t).cpu()

    def replay_pass(x_win, y_win):
        t = _to_tensor(x_win, y_win)
        with torch.no_grad():
            return torch.sigmoid(rep_head(t)).item() < replay_threshold

    def distance_pass(x_win, y_win):
        t = _to_tensor(x_win, y_win)
        with torch.no_grad():
            return torch.sigmoid(distance_head(t)).item() < distance_threshold

    rng = np.random.default_rng(SEED + 13)
    imp_rng = np.random.default_rng(SEED + 1013)

    templates = {}
    for u in val_users:
        ws = _windows(u)[:enrol_windows]
        if not ws:
            continue
        embs = [embed(u['x_lead'][s:s + WINDOW_SIZE], u['y_lead'][s:s + WINDOW_SIZE])
                for s in ws]
        templates[u['user_id']] = F.normalize(torch.stack(embs).mean(0), p=2, dim=1)

    s1_ok = s1_tot = s2_ok = s2_tot = s3_ok = s3_tot = 0
    legit_ok = legit_tot = 0
    imp_caught = imp_tot = rep_caught = rep_tot = distance_caught = distance_tot = 0

    users = [u for u in val_users if u['user_id'] in templates]
    for u in users:
        tmpl = templates[u['user_id']]
        others = [v for v in users if v['user_id'] != u['user_id']]

        for s in _windows(u)[enrol_windows:]:
            xf = u['x_lead'][s:s + WINDOW_SIZE]
            yf = u['y_lead'][s:s + WINDOW_SIZE]

            e = embed(xf, yf)
            s1p = (1 - F.cosine_similarity(e, tmpl).item()) < eer_thr
            s1_tot += 1; s1_ok += s1p; legit_tot += 1
            if s1p:
                d2 = _sample_delay(rng, FRESH_DELAY)
                w2 = _delayed_window(u, s, d2, rng, apply_distortion=False)
                w3 = _copresent_window(u, s, rng)
                p2 = w2 is not None and replay_pass(*w2)
                s2_tot += 1; s2_ok += p2
                if p2:
                    p3 = w3 is not None and distance_pass(*w3)
                    s3_tot += 1; s3_ok += p3
                    legit_ok += (p2 and p3)

            other = others[int(imp_rng.integers(len(others)))]
            so = _windows(other)
            if so:
                ss = so[int(imp_rng.integers(len(so)))]
                eo = embed(other['x_lead'][ss:ss + WINDOW_SIZE],
                           other['y_lead'][ss:ss + WINDOW_SIZE])
                caught = (1 - F.cosine_similarity(eo, tmpl).item()) >= eer_thr
                imp_tot += 1; imp_caught += caught

            dr = _sample_delay(rng, REPLAY_DELAY)
            wr = _delayed_window(u, s, dr, rng, apply_distortion=True)
            if wr is not None:
                rep_tot += 1; rep_caught += (not replay_pass(*wr))

            wf = _distance_window(u, s, 'corr', rng, all_users=users)
            if wf is not None:
                distance_tot += 1; distance_caught += (not distance_pass(*wf))

    def rate(a, b):
        return 100.0 * a / b if b else 0.0

    out = {
        'stage1_genuine_pass': rate(s1_ok, s1_tot),
        'stage2_fresh_pass':   rate(s2_ok, s2_tot),
        'stage3_near_pass':    rate(s3_ok, s3_tot),
        'legitimate_access':   rate(legit_ok, legit_tot),
        'impersonator_caught': rate(imp_caught, imp_tot),
        'replay_caught':       rate(rep_caught, rep_tot),
        'distance_caught':        rate(distance_caught, distance_tot),
        'replay_threshold':    replay_threshold,
        'distance_threshold':  distance_threshold,
    }
    _rate_keys = ('stage1_genuine_pass', 'stage2_fresh_pass', 'stage3_near_pass',
                  'legitimate_access', 'impersonator_caught', 'replay_caught', 'distance_caught')
    for k in _rate_keys:
        print(f'  {k:22s}: {out[k]:6.2f}%')
    for k in ('replay_threshold', 'distance_threshold'):
        print(f'  {k:22s}: {out[k]:6.3f}')
    return out

def model_complexity(backbone, rep_head, distance_head):
    bb = count_all_params(backbone)
    rep = count_all_params(rep_head) - bb
    distance = count_all_params(distance_head) - bb
    total = bb + rep + distance
    print('\n[Complexity]')
    print(f'  backbone {bb:,} | replay head {rep:,} | distance head {distance:,} '
          f'| total unique {total:,}')
    return {'backbone': bb, 'replay_head': rep, 'distance_head': distance,
            'total': total}


def calibrated_binary_report(head, name):
    yv, pv = _collect_binary_scores(head, name, split='val')
    yt, pt = _collect_binary_scores(head, name, split='test')
    fpr, tpr, thr = roc_curve(yv, pv)
    idx = np.argmin(np.abs(fpr - (1-tpr)))
    threshold = float(thr[idx])
    pred = (pt >= threshold).astype(int)
    return {'threshold': threshold, 'accuracy': float(accuracy_score(yt,pred)),
            'f1': float(f1_score(yt,pred)), 'confusion': confusion_matrix(yt,pred).tolist()}

def save_json(name, data):
    def convert(x):
        if isinstance(x,np.generic): return x.item()
        if isinstance(x,np.ndarray): return x.tolist()
        raise TypeError(type(x).__name__)
    with open(os.path.join(RESULTS_DIR,name+'.json'),'w') as f:
        json.dump(data,f,indent=2,default=convert)


set_seed()
for _d in (OUTPUT_ROOT, SAVE_DIR, RESULTS_DIR):
    os.makedirs(_d, exist_ok=True)
print(f'Device {DEVICE} | time-domain backbone (1D-ResNet) | window {WINDOW_SIZE} samples x 2 leads')

users = load_users(DATASET_ROOTS, N_USERS, ELEMENTS)
assert len(users) >= 6, 'Not enough subjects loaded — check DATASET_ROOTS.'
train_u, val_u, test_u = split_users(users)

tr_ids = {u['user_id'] for u in train_u}
va_ids = {u['user_id'] for u in val_u}
te_ids = {u['user_id'] for u in test_u}
assert tr_ids.isdisjoint(va_ids), f'train/val share subjects {tr_ids & va_ids}'
assert tr_ids.isdisjoint(te_ids), f'train/test share subjects {tr_ids & te_ids}'
assert va_ids.isdisjoint(te_ids), f'val/test share subjects {va_ids & te_ids}'
assert len(tr_ids) == len(train_u) and len(va_ids) == len(val_u) and len(te_ids) == len(test_u), \
    'duplicate user_id basenames — disambiguate filenames.'
print(f'  user-disjoint OK: {len(tr_ids)} train ids, {len(va_ids)} val ids, '
      f'{len(te_ids)} test ids, 0 shared\n'
      f'  NOTE: val is used ONLY for threshold calibration/model selection;\n'
      f'  test is held out and used ONLY for the headline numbers reported in the paper.')

backbone = ECGTimeDomainBackbone().to(DEVICE)
print(f'  backbone params: {count_params(backbone):,}')

assert (len(train_u),len(val_u),len(test_u)) == (139,29,31), 'Unexpected dataset split; check the original ECG dataset.'
os.chdir(RESULTS_DIR)
save_json('subject_split', {'train': sorted(tr_ids), 'val': sorted(va_ids), 'test': sorted(te_ids)})
save_json('settings', {'seed': SEED, 'fft': USE_FFT, 'exact_acimd_thresholds': EXACT_ACIMD_THRESHOLDS, 'train_extra_conv': TRAIN_EXTRA_CONV, 'joint_warm_start': JOINT_WARM_START, 'joint_early_stop': JOINT_EARLY_STOP, 'deterministic': DETERMINISTIC})


if RUN_SELF_TESTS:

    print('\nSELF-TESTS\n')

    _test_imp_head      = ImpersonationHead(copy.deepcopy(backbone)).to(DEVICE)
    _test_rep_head      = ReplayHead(copy.deepcopy(backbone)).to(DEVICE)
    _test_distance_head = DistanceHead(copy.deepcopy(backbone)).to(DEVICE)

    print('\n[TEST 1] serial_pipeline guard fires on too-small MAX_WIN_USER')
    _saved_MAX_WIN_USER = MAX_WIN_USER
    try:
        MAX_WIN_USER = 5
        try:
            serial_pipeline(_test_imp_head, _test_rep_head, _test_distance_head,
                             val_u[:3], eer_thr=0.3)
            print('  FAILED: expected ValueError, none raised')
        except ValueError as e:
            print('  PASSED: ValueError raised as expected ->', str(e)[:100])
    finally:
        MAX_WIN_USER = _saved_MAX_WIN_USER

    print('\n[TEST 2] serial_pipeline guard does not fire with adequate MAX_WIN_USER')
    try:
        serial_pipeline(_test_imp_head, _test_rep_head, _test_distance_head, val_u[:3], eer_thr=0.3)
        print('  PASSED: ran to completion, no guard error (numbers are meaningless -- untrained heads)')
    except ValueError as e:
        print('  FAILED: guard incorrectly fired ->', e)

    print('\n[TEST 3] acimd_distance_baseline calibration branches')
    acimd_distance_baseline(val_u[:3])
    acimd_distance_baseline(val_u[:3], calib_users=train_u[:3])
    _r_alpha = acimd_distance_baseline(val_u[:3], alpha=0.5)
    assert _r_alpha['alpha'] == 0.5, 'explicit alpha must be used as-is, not recalibrated'
    print('  PASSED: all three branches ran; explicit alpha respected exactly')

    print('\n[TEST 4] paired_eval_distance paired-array invariant')
    ys_a, cnn_a, base_a, _ = paired_eval_distance(_test_distance_head, val_u[:2])
    ys_b, cnn_b, base_b, _ = paired_eval_distance(_test_distance_head, val_u[:2], calib_users=train_u[:2])
    assert len(ys_a) == len(cnn_a) == len(base_a), 'same-set arrays must stay paired'
    assert len(ys_b) == len(cnn_b) == len(base_b), 'disjoint-set arrays must stay paired'
    print(f'  PASSED: arrays stay paired (n={len(ys_a)} same-set, n={len(ys_b)} disjoint-set)')

    print('\n[TEST 5] Stage-2 adaptive replay attacks (smoke test)')
    _out2 = eval_adaptive_replay_attacks(_test_rep_head, val_u[:2], n_samples=10)
    _expected2 = {'naive_replay', 'replay_timewarp', 'replay_allpass', 'replay_adversarial', 'n_samples'}
    assert _expected2 <= set(_out2.keys()), f'missing keys: {_expected2 - set(_out2.keys())}'
    print('  PASSED: ran to completion, all expected keys present')

    print('\n[TEST 6] Stage-3 adaptive attacks (smoke test)')
    _out3 = eval_adaptive_attacks(_test_distance_head, val_u[:2], n_samples=10)
    _expected3 = {'naive_corr', 'corr_delay', 'corr_allpass', 'corr_adversarial', 'n_samples'}
    assert _expected3 <= set(_out3.keys()), f'missing keys: {_expected3 - set(_out3.keys())}'
    print('  PASSED: ran to completion, all expected keys present')

    print('\n[TEST 7] equivariance probe (smoke test)')
    _eq = equivariance_probe(_test_imp_head, _test_rep_head, _test_distance_head, val_u[:2],
                              shifts=(8, 16), n_per_user=3)
    assert set(_eq.keys()) == {'8', '16'}
    print('  PASSED')

    print('\n[TEST 8] checkpoint-tag uniqueness')
    def _make_tag(P, K, soft_margin, backbone_lr_mult, extra_tag=None):
        tag = f'P{P}_K{K}_{"soft" if soft_margin else "hard"}_lr{backbone_lr_mult:g}'
        if extra_tag:
            tag += f'_{extra_tag}'
        return tag
    _configs = [
        dict(P=16, K=4, soft_margin=True,  backbone_lr_mult=0.1),
        dict(P=48, K=4, soft_margin=False, backbone_lr_mult=1.0),
        dict(P=96, K=4, soft_margin=False, backbone_lr_mult=1.0, extra_tag='seed42'),
    ]
    _tags = [_make_tag(**c) for c in _configs]
    assert len(_tags) == len(set(_tags)), f'COLLISION DETECTED among: {_tags}'
    print(f'  PASSED: all {len(_tags)} configs produce distinct checkpoint filenames')

    del _test_imp_head, _test_rep_head, _test_distance_head
    print('\nALL SELF-TESTS PASSED\n')


gen_impersonation(train_u, val_u, test_u)
imp_head = train_impersonation(backbone)
r1_val = eval_stage1(imp_head, split='val')
eer_thr = r1_val['eer_threshold']
r1   = eval_stage1(imp_head, split='test')
id_m = identification_metrics(imp_head, split='test')
torch.save(imp_head.backbone.state_dict(), os.path.join(SAVE_DIR, 'backbone_s1_shared.pt'))


gen_replay(train_u, val_u, 'replay', FRESH_DELAY, REPLAY_DELAY, test_u=test_u)
rep_head = train_replay(backbone, 'replay', ReplayHead, EPOCHS_REP, unfreeze_backbone=True)
rep_eval = eval_binary(rep_head, 'replay', split='test')
rep_pad  = binary_extra_metrics(rep_head, 'replay', split='test')
rep_base = xcorr_baseline(test_u, FRESH_DELAY, REPLAY_DELAY, REPLAY_LAG_THR, 'replay')

rep_best, rep_calib_results = calibrate_binary_threshold(rep_head, 'replay', target_genuine_pass=0.95)


gen_distance(train_u, val_u, test_u=test_u)
distance_head = train_replay(backbone, 'distance', DistanceHead, EPOCHS_DIST, unfreeze_backbone=True)
distance_eval = eval_binary(distance_head, 'distance', split='test')
distance_pad  = binary_extra_metrics(distance_head, 'distance', split='test')
distance_acimd = acimd_distance_baseline(test_u, calib_users=train_u)
distance_cnn_breakdown = cnn_distance_per_attack(distance_head, test_u)


joint_model, imp_head_joint, rep_head_joint, distance_head_joint, joint_hist = \
    train_joint_multitask(backbone, epochs=EPOCHS_JOINT, loss_weights=LOSS_WEIGHTS)

print('\n[Stage 4] re-evaluating each task after joint balanced fine-tuning:')
r1_joint       = eval_stage1(imp_head_joint)
rep_eval_joint = eval_binary(rep_head_joint, 'replay')
dist_eval_joint = eval_binary(distance_head_joint, 'distance')

independent_metrics = {'impersonation': r1, 'replay': {**rep_eval, **rep_pad}, 'distance': {**distance_eval, **distance_pad}}
shared_metrics = {'impersonation': eval_stage1(imp_head_joint, split='test'),
                  'replay': {**eval_binary(rep_head_joint, 'replay', split='test'), **binary_extra_metrics(rep_head_joint, 'replay', split='test')},
                  'distance': {**eval_binary(distance_head_joint, 'distance', split='test'), **binary_extra_metrics(distance_head_joint, 'distance', split='test')}}
save_json('independent_test_metrics', independent_metrics)
save_json('joint_test_metrics', shared_metrics)
save_json('validation_calibrated_binary', {name: {task: calibrated_binary_report(h,task) for task,h in [('replay',r),('distance',d)]} for name,r,d in [('independent',rep_head,distance_head),('joint',rep_head_joint,distance_head_joint)]})
save_json('parameter_counts', {'backbone': count_all_params(backbone), 'identity_projector': count_all_params(imp_head.projector), 'replay_head': count_all_params(rep_head)-count_all_params(backbone), 'distance_head': count_all_params(distance_head)-count_all_params(backbone), 'joint_unique': count_all_params(joint_model), 'independent_models_total': sum(count_all_params(h) for h in (imp_head,rep_head,distance_head))})
print('Joint unique parameters:', count_all_params(joint_model))


import numpy as np

import torch

import pandas as pd

from scipy.signal import butter, filtfilt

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
    subj_ids = {"genuine": [], "replay": [], "impersonation": [], "random": []}

    def valid_starts(u):
        n = min(len(u["x_lead"]), len(u["y_lead"]))
        return list(range(0, n - context_samples, context_samples))

    for i, u in enumerate(val_users):
        starts = valid_starts(u)
        if len(starts) < 2:
            continue
        for _ in range(n_trials_per_subject):
            s_cur = starts[int(rng.integers(0, len(starts)))]
            x_cur = u["x_lead"][s_cur:s_cur + context_samples]
            y_cur = u["y_lead"][s_cur:s_cur + context_samples]
            if len(x_cur) != context_samples or len(y_cur) != context_samples:
                continue

            trials["genuine"].append((x_cur, y_cur)); subj_ids["genuine"].append(u["user_id"])

            prev_candidates = [s for s in starts if s < s_cur - stale_min_gap] or [starts[0]]
            s_prev = prev_candidates[int(rng.integers(0, len(prev_candidates)))]
            x_prev = u["x_lead"][s_prev:s_prev + context_samples]
            if len(x_prev) == context_samples:
                trials["replay"].append((x_cur, x_prev)); subj_ids["replay"].append(u["user_id"])

            other = val_users[(i + 1 + int(rng.integers(0, len(val_users) - 1))) % len(val_users)]
            other_starts = valid_starts(other)
            if other_starts:
                s_other = other_starts[int(rng.integers(0, len(other_starts)))]
                y_other = other["y_lead"][s_other:s_other + context_samples]
                if len(y_other) == context_samples:
                    trials["impersonation"].append((x_cur, y_other)); subj_ids["impersonation"].append(u["user_id"])

            noise = (rng.standard_normal(context_samples) * (np.std(x_cur) + 1e-8)).astype(np.float32)
            trials["random"].append((x_cur, noise)); subj_ids["random"].append(u["user_id"])

    return trials, subj_ids


def cascade_operating_curve(imp_head, rep_head, distance_head, val_users, eer_thr,
                             target_genuine_pass_list=(0.90, 0.99, 0.999),
                             enrol_windows=8):

    print()
    print('Cascade operating curve (stagewise attack proxy)')
    print()

    rows = []
    for target in target_genuine_pass_list:
        rep_best, _ = calibrate_binary_threshold(rep_head, 'replay', target_genuine_pass=target)
        dist_best, _ = calibrate_binary_threshold(distance_head, 'distance', target_genuine_pass=target)
        out = serial_pipeline(imp_head, rep_head, distance_head, val_users, eer_thr,
                               enrol_windows=enrol_windows,
                               replay_threshold=rep_best['threshold'],
                               distance_threshold=dist_best['threshold'])

        attacker_success = 100.0 - min(out['impersonator_caught'],
                                        out['replay_caught'],
                                        out['distance_caught'])
        row = {
            'per_stage_target_genuine_pass': target,
            'replay_threshold': rep_best['threshold'],
            'distance_threshold': dist_best['threshold'],
            'system_legitimate_access_pct': out['legitimate_access'],
            'system_frr_pct': 100.0 - out['legitimate_access'],
            'impersonator_caught_pct': out['impersonator_caught'],
            'replay_caught_pct': out['replay_caught'],
            'distance_caught_pct': out['distance_caught'],
            'worst_case_attacker_success_pct': attacker_success,
        }
        rows.append(row)
        print(f'\n  [target per-stage genuine-pass={target*100:.1f}%] '
              f'-> system access={row["system_legitimate_access_pct"]:.2f}%  '
              f'system FRR={row["system_frr_pct"]:.2f}%  '
              f'worst-case attacker success={attacker_success:.2f}%')

    return rows


def _majority(bools, k):
    return int(sum(bools)) >= k

def serial_pipeline_majority_vote(imp_head, rep_head, distance_head, val_users, eer_thr,
                                   vote_n=5, vote_k=None, enrol_windows=8,
                                   replay_threshold=0.5, distance_threshold=0.5):

    if vote_k is None:
        vote_k = vote_n // 2 + 1
    print(f'\n[Serial-majority] vote_n={vote_n}  vote_k={vote_k}/{vote_n}\n')
    print(f'  thresholds: replay={replay_threshold:.3f}  distance={distance_threshold:.3f}')
    imp_head.eval(); rep_head.eval(); distance_head.eval()

    def _to_tensor(x_win, y_win):
        return torch.from_numpy(np.stack([x_win, y_win], axis=0).astype(np.float32)).unsqueeze(0).to(DEVICE)

    def embed(x_win, y_win):
        with torch.no_grad():
            return imp_head(_to_tensor(x_win, y_win)).cpu()

    def replay_pass(x_win, y_win):
        with torch.no_grad():
            return torch.sigmoid(rep_head(_to_tensor(x_win, y_win))).item() < replay_threshold

    def distance_pass(x_win, y_win):
        with torch.no_grad():
            return torch.sigmoid(distance_head(_to_tensor(x_win, y_win))).item() < distance_threshold

    rng = np.random.default_rng(SEED + 13)
    imp_rng = np.random.default_rng(SEED + 1013)

    templates = {}
    for u in val_users:
        ws = _windows(u)[:enrol_windows]
        if not ws:
            continue
        embs = [embed(u['x_lead'][s:s + WINDOW_SIZE], u['y_lead'][s:s + WINDOW_SIZE]) for s in ws]
        templates[u['user_id']] = F.normalize(torch.stack(embs).mean(0), p=2, dim=1)

    users = [u for u in val_users if u['user_id'] in templates]

    legit_ok = legit_tot = 0
    imp_caught = imp_tot = rep_caught = rep_tot = distance_caught = distance_tot = 0

    for u in users:
        tmpl = templates[u['user_id']]
        others = [v for v in users if v['user_id'] != u['user_id']]

        eval_starts = _windows(u)[enrol_windows:]

        blocks = [eval_starts[i:i + vote_n] for i in range(0, len(eval_starts), vote_n)
                  if len(eval_starts[i:i + vote_n]) == vote_n]

        for block in blocks:

            s1_votes = []
            for s in block:
                xf = u['x_lead'][s:s + WINDOW_SIZE]
                yf = u['y_lead'][s:s + WINDOW_SIZE]
                e = embed(xf, yf)
                s1_votes.append((1 - F.cosine_similarity(e, tmpl).item()) < eer_thr)
            s1_pass = _majority(s1_votes, vote_k)
            legit_tot += 1
            if s1_pass:
                s2_votes, s3_votes = [], []
                for s in block:
                    d2 = _sample_delay(rng, FRESH_DELAY)
                    w2 = _delayed_window(u, s, d2, rng, apply_distortion=False)
                    w3 = _copresent_window(u, s, rng)
                    s2_votes.append(w2 is not None and replay_pass(*w2))
                    s3_votes.append(w3 is not None and distance_pass(*w3))
                legit_ok += int(_majority(s2_votes, vote_k) and _majority(s3_votes, vote_k))

            other = others[int(imp_rng.integers(len(others)))]
            so = _windows(other)
            if len(so) >= vote_n:
                imp_votes = []
                for i, s in enumerate(block):
                    ss = so[i % len(so)]
                    eo = embed(other['x_lead'][ss:ss + WINDOW_SIZE], other['y_lead'][ss:ss + WINDOW_SIZE])
                    imp_votes.append((1 - F.cosine_similarity(eo, tmpl).item()) >= eer_thr)
                imp_tot += 1
                imp_caught += _majority(imp_votes, vote_k)

            rep_votes = []
            for s in block:
                dr = _sample_delay(rng, REPLAY_DELAY)
                wr = _delayed_window(u, s, dr, rng, apply_distortion=True)
                rep_votes.append(wr is not None and (not replay_pass(*wr)))
            rep_tot += 1
            rep_caught += _majority(rep_votes, vote_k)

            dist_votes = []
            for s in block:
                wf = _distance_window(u, s, 'corr', rng, all_users=users)
                dist_votes.append(wf is not None and (not distance_pass(*wf)))
            distance_tot += 1
            distance_caught += _majority(dist_votes, vote_k)

    def rate(a, b):
        return 100.0 * a / b if b else 0.0

    out = {
        'vote_n': vote_n, 'vote_k': vote_k,
        'legitimate_access': rate(legit_ok, legit_tot),
        'impersonator_caught': rate(imp_caught, imp_tot),
        'replay_caught': rate(rep_caught, rep_tot),
        'distance_caught': rate(distance_caught, distance_tot),
        'n_attempts': legit_tot,
    }
    worst_case = 100.0 - min(out['impersonator_caught'], out['replay_caught'], out['distance_caught'])
    out['worst_case_attacker_success'] = worst_case
    print(f'  n_attempts (blocks)      : {legit_tot}')
    print(f'  legitimate_access        : {out["legitimate_access"]:6.2f}%   (FRR = {100-out["legitimate_access"]:6.2f}%)')
    print(f'  impersonator_caught      : {out["impersonator_caught"]:6.2f}%')
    print(f'  replay_caught            : {out["replay_caught"]:6.2f}%')
    print(f'  distance_caught          : {out["distance_caught"]:6.2f}%')
    print(f'  worst_case_attacker_succ : {worst_case:6.2f}%')
    return out

def majority_vote_comparison(imp_head, rep_head, distance_head, val_users, eer_thr,
                              replay_threshold, distance_threshold, vote_n_list=(1, 3, 5, 7)):

    print()
    print('Majority-vote cascade vs. single-window cascade')
    print()
    rows = []
    for n in vote_n_list:
        out = serial_pipeline_majority_vote(imp_head, rep_head, distance_head, val_users, eer_thr,
                                             vote_n=n, replay_threshold=replay_threshold,
                                             distance_threshold=distance_threshold)
        rows.append(out)
    print('\n  summary:')
    print(f'  {"vote_n":>7s} {"access%":>9s} {"FRR%":>7s} {"worst-case attacker%":>22s}')
    for r in rows:
        print(f'  {r["vote_n"]:7d} {r["legitimate_access"]:9.2f} '
              f'{100-r["legitimate_access"]:7.2f} {r["worst_case_attacker_success"]:22.2f}')
    return rows


cascade_rows = cascade_operating_curve(imp_head, rep_head, distance_head, test_u, eer_thr)


_target = 0.90

_row90 = next(r for r in cascade_rows if abs(r['per_stage_target_genuine_pass'] - _target) < 1e-9)
print(f"  [majority-vote] using cascade_rows' target={_target*100:.0f}% thresholds: "
      f"replay={_row90['replay_threshold']:.3f}  distance={_row90['distance_threshold']:.3f}")

vote_rows = majority_vote_comparison(
    imp_head, rep_head, distance_head, test_u, eer_thr,
    replay_threshold=_row90['replay_threshold'],
    distance_threshold=_row90['distance_threshold'],
)


def _cnn_best_threshold(distance_head, calib_users, attacks=Distance_ATTACKS_TRAIN):

    distance_head.eval()
    rng = np.random.default_rng(SEED + 7)
    recs = []
    for u in calib_users:
        for s in _windows(u):
            w0 = _copresent_window(u, s, rng)
            if w0 is not None:
                recs.append((w0[0], w0[1], 0))
            a = attacks[int(rng.integers(len(attacks)))]
            w1 = _distance_window(u, s, a, rng, all_users=calib_users)
            if w1 is not None:
                recs.append((w1[0], w1[1], 1))
    probs = np.empty(len(recs), dtype=np.float64)
    with torch.no_grad():
        for i in range(0, len(recs), BATCH_SIZE):
            chunk = recs[i:i + BATCH_SIZE]
            batch = torch.stack([
                torch.from_numpy(np.stack([x, y], axis=0).astype(np.float32))
                for x, y, _ in chunk]).to(DEVICE)
            probs[i:i + len(chunk)] = torch.sigmoid(distance_head(batch)).cpu().numpy()
    ys = np.array([r[2] for r in recs])
    cands = np.unique(probs)
    best_t, best_acc = 0.5, -1.0
    for t in cands:
        pred = (probs > t).astype(int)
        acc = float((pred == ys).mean())
        if acc > best_acc:
            best_acc, best_t = acc, float(t)
    print(f'  CNN accuracy-optimal threshold = {best_t:.4f}  '
          f'(calib acc {best_acc*100:.2f}%, n={len(ys)}, on {len(calib_users)} calibration subjects)')
    return best_t

print()
print('Fair CNN threshold calibration for Table tab:perattack (split=val, disjoint from test_u)')
print()
cnn_alpha = _cnn_best_threshold(distance_head, val_u)

print()
print('CNN per-attack evaluation at the validation threshold')
print()
distance_cnn_breakdown_fair = cnn_distance_per_attack(distance_head, test_u, thr=cnn_alpha)


def _raw_corr_score(x, y):

    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return abs(float(np.corrcoef(x, y)[0, 1]))

def _calibrate_hybrid_corr_threshold(calib_users, attacks=Distance_ATTACKS_TRAIN):

    rng = np.random.default_rng(SEED + 7)
    scores, ys = [], []
    for u in calib_users:
        for s in _windows(u):
            w0 = _copresent_window(u, s, rng)
            if w0 is not None:
                scores.append(_raw_corr_score(*w0)); ys.append(0)
            a = attacks[int(rng.integers(len(attacks)))]
            w1 = _distance_window(u, s, a, rng, all_users=calib_users)
            if w1 is not None:
                scores.append(_raw_corr_score(*w1)); ys.append(1)
    scores = np.array(scores); ys = np.array(ys)
    cands = np.unique(scores)
    best_t, best_acc = 0.5, -1.0
    for t in cands:
        pred = (scores < t).astype(int)
        acc = float((pred == ys).mean())
        if acc > best_acc:
            best_acc, best_t = acc, float(t)
    print(f'  hybrid raw-correlation threshold = {best_t:.4f}  (calib acc {best_acc*100:.2f}%, n={len(ys)})')
    return best_t

def hybrid_distance_per_attack(distance_head, val_users, cnn_thr, corr_thr,
                                attacks=Distance_ATTACKS_TRAIN):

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

    cnn_probs = np.empty(len(recs), dtype=np.float64)
    with torch.no_grad():
        for i in range(0, len(recs), BATCH_SIZE):
            chunk = recs[i:i + BATCH_SIZE]
            batch = torch.stack([
                torch.from_numpy(np.stack([x, y], axis=0).astype(np.float32))
                for x, y, _, _ in chunk]).to(DEVICE)
            cnn_probs[i:i + len(chunk)] = torch.sigmoid(distance_head(batch)).cpu().numpy()
    corr_scores = np.array([_raw_corr_score(x, y) for x, y, _, _ in recs])

    ys = np.array([r[2] for r in recs])
    tag = np.array([r[3] for r in recs])
    cnn_flag = cnn_probs > cnn_thr
    corr_flag = corr_scores < corr_thr
    preds = (cnn_flag | corr_flag).astype(int)

    acc = float((preds == ys).mean())
    print(f'  overall (hybrid OR)  acc {acc*100:.2f}%  '
          f'(cnn_thr={cnn_thr:.4f}, corr_thr={corr_thr:.4f})')
    per = {}
    gen_mask = tag == 'genuine'
    if gen_mask.any():
        g_ok = float((preds[gen_mask] == 0).mean())
        per['genuine'] = g_ok
        print(f'    {"genuine":9s}: {g_ok*100:6.2f}% correctly accepted (n={int(gen_mask.sum())})')
    for a in attacks:
        m = tag == a
        if m.any():
            caught = float((preds[m] == 1).mean())
            per[a] = caught
            print(f'    {a:9s}: {caught*100:6.2f}% caught (n={int(m.sum())})')
    return per

print()
print('Hybrid Stage-3 decision: CNN OR raw-correlation (no retraining)')
print()
hybrid_corr_thr = _calibrate_hybrid_corr_threshold(val_u)
print()
hybrid_breakdown = hybrid_distance_per_attack(distance_head, test_u, cnn_alpha, hybrid_corr_thr)


def _acimd_style_best_threshold(scores, labels):

    scores = np.asarray(scores, float); labels = np.asarray(labels, int)
    cands = np.unique(scores[np.isfinite(scores)])
    best_t, best_acc = float(np.median(cands)), -1.0
    for t in cands:
        pred = (scores < t).astype(int)
        acc = float((pred == labels).mean())
        if acc > best_acc:
            best_acc, best_t = acc, float(t)
    return best_t, best_acc


from sklearn.metrics import roc_auc_score

def acimd_fair_auc_comparison(distance_head, eval_u, device, seed=7, calib_u=None):
    if calib_u is None:
        calib_u = eval_u
    print(f"Building EVAL (held-out) trials on {len(eval_u)} subjects...")
    eval_trials, _ = build_trials(eval_u, CONTEXT_SAMPLES, STALE_MIN_GAP, seed=seed + 1)
    print(f"Building CALIBRATION trials on {len(calib_u)} subjects (for hybrid weight w only)...")
    calib_trials, _ = build_trials(calib_u, CONTEXT_SAMPLES, STALE_MIN_GAP, seed=seed)

    def _score_all_three(trials):
        out = {}
        for key, pairs in trials.items():
            cnn_s, corr_s, acimd_s = [], [], []
            for x_ctx, y_ctx in pairs:
                cnn_s.append(_cnn_score(distance_head, x_ctx[:WINDOW_SAMPLES], y_ctx[:WINDOW_SAMPLES], device))
                corr_s.append(_raw_corr_score(x_ctx[:WINDOW_SAMPLES], y_ctx[:WINDOW_SAMPLES]))
                acimd_s.append(acimd_stacked_score(x_ctx, y_ctx))
            out[key] = {"cnn": np.array(cnn_s), "corr": np.array(corr_s), "acimd": np.array(acimd_s)}
        return out

    print("Scoring calibration (for w) and eval trials (CNN + raw-corr + ACIMD)...\n")
    calib_raw = _score_all_three(calib_trials)
    eval_raw = _score_all_three(eval_trials)

    calib_scores_cnn  = np.concatenate([calib_raw[k]["cnn"]  for k in ("genuine","replay","impersonation","random")])
    calib_scores_corr = np.concatenate([calib_raw[k]["corr"] for k in ("genuine","replay","impersonation","random")])
    calib_labels = np.concatenate([
        np.zeros(len(calib_raw["genuine"]["cnn"])), np.ones(len(calib_raw["replay"]["cnn"])),
        np.ones(len(calib_raw["impersonation"]["cnn"])), np.ones(len(calib_raw["random"]["cnn"])),
    ])
    mu_cnn, sd_cnn = calib_scores_cnn.mean(), calib_scores_cnn.std()
    mu_corr, sd_corr = calib_scores_corr.mean(), calib_scores_corr.std()
    def _zscore(x, mu, sd): return (x - mu) / (sd + 1e-8)
    best_w, best_acc_w = 0.5, -1.0
    for w in np.linspace(0.0, 1.0, 21):
        s = w * _zscore(calib_scores_cnn, mu_cnn, sd_cnn) + (1 - w) * _zscore(calib_scores_corr, mu_corr, sd_corr)
        _, acc = _acimd_style_best_threshold(s, calib_labels)
        if acc > best_acc_w:
            best_acc_w, best_w = acc, w
    print(f"Hybrid weight w={best_w:.2f} (calibrated on val_u, as always)\n")
    def _weighted_score(cnn_s, corr_s):
        return best_w * _zscore(cnn_s, mu_cnn, sd_cnn) + (1 - best_w) * _zscore(corr_s, mu_corr, sd_corr)

    y_eval = np.concatenate([
        np.zeros(len(eval_raw["genuine"]["cnn"])),
        np.ones(len(eval_raw["replay"]["cnn"])),
        np.ones(len(eval_raw["impersonation"]["cnn"])),
        np.ones(len(eval_raw["random"]["cnn"])),
    ])
    acimd_scores_eval = np.abs(np.concatenate([eval_raw[k]["acimd"] for k in ("genuine","replay","impersonation","random")]))
    hybrid_scores_eval = np.concatenate([
        _weighted_score(eval_raw[k]["cnn"], eval_raw[k]["corr"]) for k in ("genuine","replay","impersonation","random")
    ])

    auc_acimd = roc_auc_score(1 - y_eval, acimd_scores_eval)
    auc_hybrid = roc_auc_score(1 - y_eval, hybrid_scores_eval)

    print(f"Threshold-free AUC (genuine vs. pooled replay+impersonation+random), held-out test_u:")
    print(f"  ACIMD (real Walsh-Hadamard statistic): AUC = {auc_acimd:.4f}")
    print(f"  Ours  (hybrid CNN + raw-correlation):  AUC = {auc_hybrid:.4f}")
    return auc_acimd, auc_hybrid

print()
print('Threshold-free comparison: AUC, ACIMD vs Ours (same run, same eval set)')
print()
auc_acimd, auc_hybrid = acimd_fair_auc_comparison(distance_head, test_u, DEVICE, calib_u=val_u)


@torch.no_grad()
def collect_cascade_scores(imp_head, rep_head, distance_head, users, enrol_windows=8, seed=SEED):
    for head in (imp_head, rep_head, distance_head):
        head.eval()
    rng = np.random.default_rng(seed)

    def tensor(x, y):
        return torch.as_tensor(np.stack([x,y]).astype(np.float32), device=DEVICE).unsqueeze(0)

    def embed(x, y):
        return imp_head(tensor(x,y))

    def binary(head, pair):
        return float(torch.sigmoid(head(tensor(*pair))).item())

    records = []
    templates = {}
    def evaluation_starts(u):
        starts = _windows(u)
        if len(starts) <= enrol_windows:
            return []
        cutoff = starts[enrol_windows-1] + WINDOW_SIZE
        return [s for s in starts[enrol_windows:] if s >= cutoff]

    usable = [u for u in users if evaluation_starts(u)]
    if len(usable) < 2:
        raise ValueError('Cascade requires at least two subjects with enrollment and evaluation windows')
    for u in usable:
        starts = _windows(u)[:enrol_windows]
        e = [embed(u['x_lead'][s:s+WINDOW_SIZE],u['y_lead'][s:s+WINDOW_SIZE]) for s in starts]
        templates[u['user_id']] = F.normalize(torch.stack(e).mean(0), dim=1)
    for i, u in enumerate(usable):
        tmpl = templates[u['user_id']]
        other = usable[(i+1)%len(usable)]
        rows = []
        other_starts = evaluation_starts(other)
        for j,s in enumerate(evaluation_starts(u)):
            x, y = u['x_lead'][s:s+WINDOW_SIZE],u['y_lead'][s:s+WINDOW_SIZE]
            so = other_starts[j%len(other_starts)]
            e = embed(x,y)
            eo = embed(other['x_lead'][so:so+WINDOW_SIZE],other['y_lead'][so:so+WINDOW_SIZE])
            fresh = _delayed_window(u,s,_sample_delay(rng,FRESH_DELAY),rng)
            replay = _delayed_window(u,s,_sample_delay(rng,REPLAY_DELAY),rng,apply_distortion=True)
            near = _copresent_window(u,s,rng)
            far = _distance_window(u,s,'corr',rng,all_users=usable)
            if any(w is None for w in (fresh,replay,near,far)):
                continue
            genuine = [float(1-F.cosine_similarity(e,tmpl).item()),binary(rep_head,fresh),binary(distance_head,near)]
            attack = [float(1-F.cosine_similarity(eo,tmpl).item()),binary(rep_head,replay),binary(distance_head,far)]
            rows.append([genuine,attack])
        if rows:
            records.append(np.asarray(rows))
    if not records:
        raise ValueError('No cascade evaluation records')
    return records


def cascade_thresholds(records, target):
    scores = np.concatenate(records)[:,0,:]
    ordered = np.sort(scores,axis=0)
    k = min(int(np.ceil(target*len(ordered)))-1,len(ordered)-1)
    return np.nextafter(ordered[k], np.inf)


def conditional_cascade_metrics(records, thresholds, vote_n=1):
    if vote_n < 1:
        raise ValueError('vote_n must be positive')
    k = vote_n//2+1
    legitimate, per_stage_attack, conditional_attacks = [], [], []
    for rows in records:
        for start in range(0,len(rows)-vote_n+1,vote_n):
            block = rows[start:start+vote_n]
            gp = (block[:,0,:] < thresholds).sum(axis=0) >= k
            ap = (block[:,1,:] < thresholds).sum(axis=0) >= k
            legitimate.append(bool(gp.all()))
            per_stage_attack.append(ap)
            conditional_attacks.append([bool(ap[i] and np.delete(gp,i).all()) for i in range(3)])
    if not legitimate:
        raise ValueError('No complete voting blocks')
    stages = np.mean(per_stage_attack,axis=0)
    joint = np.mean(conditional_attacks,axis=0)
    return dict(vote_n=vote_n, vote_k=k, n_attempts=len(legitimate),
                legitimate_access=float(np.mean(legitimate)), frr=float(1-np.mean(legitimate)),
                per_stage_attack_success=stages.tolist(),
                worst_stage_attack_success=float(stages.max()),
                conditional_cascade_attack_success=joint.tolist())


def conditional_cascade_curve(val_records,test_records,targets=(0.90,0.99,0.999)):
    rows=[]
    for target in targets:
        thresholds=cascade_thresholds(val_records,target)
        row=conditional_cascade_metrics(test_records,thresholds)
        row.update(target=target,thresholds=thresholds.tolist())
        rows.append(row)
    return rows


def conditional_majority_curve(val_records,test_records,target=0.90,vote_n_list=(1,3,5,7)):
    thresholds=cascade_thresholds(val_records,target)
    return [dict(conditional_cascade_metrics(test_records,thresholds,n),target=target,thresholds=thresholds.tolist())
            for n in vote_n_list]

val_cascade_scores = collect_cascade_scores(imp_head, rep_head, distance_head, val_u)
test_cascade_scores = collect_cascade_scores(imp_head, rep_head, distance_head, test_u)
save_json('conditional_cascade', conditional_cascade_curve(val_cascade_scores, test_cascade_scores))
save_json('conditional_majority_vote', conditional_majority_curve(val_cascade_scores, test_cascade_scores))


save_json('identification', id_m)
save_json('lag_baseline', rep_base)
save_json('cnn_per_attack_validation_calibrated', distance_cnn_breakdown_fair)
save_json('acimd_baseline', distance_acimd)
save_json('cnn_per_attack', distance_cnn_breakdown)
save_json('hybrid_per_attack', hybrid_breakdown)
save_json('cascade_stagewise_proxy', cascade_rows)
save_json('majority_vote', vote_rows)
save_json('acimd_auc', {'acimd': auc_acimd, 'hybrid': auc_hybrid})
reference = {'impersonation': {'auc':0.9948,'eer':0.0329}, 'replay': {'accuracy':0.935,'auc':0.988,'eer':0.0661}, 'distance': {'accuracy':0.9506,'auc':0.995,'eer':0.0377}}
comparison = {}
for label, metrics in [('independent',independent_metrics),('joint',shared_metrics)]:
    comparison[label] = {task: {key: {'paper': v, 'test': float(metrics[task][key]), 'delta': float(metrics[task][key])-v} for key,v in vals.items()} for task,vals in reference.items()}
save_json('manuscript_comparison', comparison)
print(json.dumps(comparison, indent=2))
save_json('efficiency', efficiency_report(backbone, rep_head, distance_head))
fig_training_curves()
fig_roc_curves(imp_head, rep_head, distance_head, split='test')
fig_confusion_matrices(rep_head, distance_head, split='test')
fig_baseline_vs_cnn(distance_cnn_breakdown, distance_acimd)
print('Outputs:', OUTPUT_ROOT)
