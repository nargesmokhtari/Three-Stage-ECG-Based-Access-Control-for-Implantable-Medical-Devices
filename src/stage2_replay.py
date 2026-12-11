import numpy as np
from .config import WINDOW_SIZE, REPLAY_SNR_DB, NOISE_STD, RNG, DATA_STORE
from .preprocessing import _windows
from .attack_simulation import apply_hardware_distortion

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
        y = apply_hardware_distortion(y, snr_db=REPLAY_SNR_DB, rng=rng)
    else:
        y = y + rng.normal(0.0, NOISE_STD * (np.std(y) + 1e-8), size=y.shape)
    return x, y


def gen_replay(train_u, val_u, name, lo_hi_0, lo_hi_1, test_u=None):
    print(f'\n[{name}] generating raw windows ...')
    out = {}
    for split, group in ([('train', train_u), ('val', val_u)] if test_u is None else [('test', test_u)]):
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
    DATA_STORE.setdefault(name, {}).update(out)
