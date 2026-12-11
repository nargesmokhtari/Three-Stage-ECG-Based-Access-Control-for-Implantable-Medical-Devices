import numpy as np
from .config import (WINDOW_SIZE, STALE_MIN_GAP, LAMBDA_DECAY, NOISE_STD, D_NEAR, D_FAR, CORR_GAIN, Distance_ATTACKS_TRAIN, RNG, DATA_STORE)
from .preprocessing import _windows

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
        bz = bz - (np.dot(xz, bz) / max(float(np.dot(xz, xz)), 1e-12)) * xz
        ez = bz
    ez = ez / (ez.std() + 1e-8)

    yz_new = T * xz + np.sqrt(max(0.0, 1.0 - T * T)) * ez
    y = yz_new * y_co.std() + y_co.mean()
    y = y + rng.normal(0.0, NOISE_STD * (np.std(y) + 1e-8), size=W)
    return x, y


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
    return None


def gen_distance(train_u, val_u, attacks=Distance_ATTACKS_TRAIN, test_u=None):
    print('\n[distance] generating raw co-presence windows ...')
    out = {}
    for split, group in ([('train', train_u), ('val', val_u)] if test_u is None else [('test', test_u)]):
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
    DATA_STORE.setdefault('distance', {}).update(out)
