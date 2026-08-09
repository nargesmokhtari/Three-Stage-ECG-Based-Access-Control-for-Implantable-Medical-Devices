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
from .stage3_distance import _distance_window, _copresent_window
from .stage2_replay import _delayed_window, _sample_delay
from .preprocessing import _windows
from .calibration import calibrate_binary_threshold
from .models import count_all_params


def serial_pipeline(imp_head, rep_head, distance_head, val_users, eer_thr, enrol_windows=8,
                     replay_threshold=0.5, distance_threshold=0.5):
    print('\n' + '=' * 60 + '\n[Serial] end-to-end chained evaluation\n' + '=' * 60)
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
            return torch.sigmoid(rep_head(t)).item() < replay_threshold      # 0 = fresh

    def distance_pass(x_win, y_win):
        t = _to_tensor(x_win, y_win)
        with torch.no_grad():
            return torch.sigmoid(distance_head(t)).item() < distance_threshold    # 0 = direct

    rng = np.random.default_rng(SEED + 13)

    # enrol templates (mean embedding of a few fresh windows per user)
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
        other = random.choice([v for v in users if v['user_id'] != u['user_id']])
        for s in _windows(u)[enrol_windows:]:       # eval windows (not enrolment)
            xf = u['x_lead'][s:s + WINDOW_SIZE]
            yf = u['y_lead'][s:s + WINDOW_SIZE]

            # legitimate access: must pass all three
            e = embed(xf, yf)
            s1p = (1 - F.cosine_similarity(e, tmpl).item()) < eer_thr
            s1_tot += 1; s1_ok += s1p; legit_tot += 1
            if s1p:
                d2 = _sample_delay(rng, FRESH_DELAY)
                w2 = _delayed_window(u, s, d2, rng, apply_distortion=False)
                w3 = _copresent_window(u, s, rng)        # legit = genuine co-presence
                p2 = w2 is not None and replay_pass(*w2)
                s2_tot += 1; s2_ok += p2
                if p2:
                    p3 = w3 is not None and distance_pass(*w3)
                    s3_tot += 1; s3_ok += p3
                    legit_ok += (p2 and p3)

            # impersonator
            so = _windows(other)
            if so:
                ss = so[len(so) // 2]
                eo = embed(other['x_lead'][ss:ss + WINDOW_SIZE],
                           other['y_lead'][ss:ss + WINDOW_SIZE])
                caught = (1 - F.cosine_similarity(eo, tmpl).item()) >= eer_thr
                imp_tot += 1; imp_caught += caught

            # replay attacker (realistic hardware-distorted replay)
            dr = _sample_delay(rng, REPLAY_DELAY)
            wr = _delayed_window(u, s, dr, rng, apply_distortion=True)
            if wr is not None:
                rep_tot += 1; rep_caught += (not replay_pass(*wr))

            # distance attacker: correlation-MATCHED forgery -- the hardest case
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
        print(f'  {k:22s}: {out[k]:6.3f}')          # a threshold, not a percentage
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


def cascade_operating_curve(imp_head, rep_head, distance_head, val_users, eer_thr,
                             target_genuine_pass_list=(0.90, 0.99, 0.999),
                             enrol_windows=8):
    print('=' * 70)
    print('End-to-end cascade operating curve (revision point: "No end-to-end '
          'cascade operating point is reported")')
    print('=' * 70)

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

    safe = [r for r in rows if r['worst_case_attacker_success_pct'] <= 1.0]
    if safe:
        chosen = max(safe, key=lambda r: r['system_legitimate_access_pct'])
        print(f'\n  Recommended operating point (worst-case attacker success <= 1%, '
              f'max legitimate access): per-stage target='
              f'{chosen["per_stage_target_genuine_pass"]*100:.1f}%, '
              f'system access={chosen["system_legitimate_access_pct"]:.2f}%, '
              f'worst-case attacker success={chosen["worst_case_attacker_success_pct"]:.2f}%')
    else:
        print('\n  [warning] no swept operating point reached worst-case attacker '
              'success <= 1%; widen target_genuine_pass_list toward stricter '
              '(lower) per-stage pass rates.')
    return rows


cascade_rows = cascade_operating_curve(imp_head, rep_head, distance_head, val_u, r1['eer_threshold'])


def _majority(bools, k):
    return int(sum(bools)) >= k


def serial_pipeline_majority_vote(imp_head, rep_head, distance_head, val_users, eer_thr,
                                   vote_n=5, vote_k=None, enrol_windows=8,
                                   replay_threshold=0.5, distance_threshold=0.5):
    if vote_k is None:
        vote_k = vote_n // 2 + 1
    print('\n' + '=' * 60 + f'\n[Serial-majority] vote_n={vote_n}  vote_k={vote_k}/{vote_n}\n' + '=' * 60)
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
        other = random.choice([v for v in users if v['user_id'] != u['user_id']])
        eval_starts = _windows(u)[enrol_windows:]
        blocks = [eval_starts[i:i + vote_n] for i in range(0, len(eval_starts), vote_n)
                  if len(eval_starts[i:i + vote_n]) == vote_n]

        for block in blocks:
            # legitimate attempt: block of genuine co-present windows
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

            # impersonator attempt: block of windows from a DIFFERENT user
            so = _windows(other)
            if len(so) >= vote_n:
                imp_votes = []
                for i, s in enumerate(block):
                    ss = so[i % len(so)]
                    eo = embed(other['x_lead'][ss:ss + WINDOW_SIZE], other['y_lead'][ss:ss + WINDOW_SIZE])
                    imp_votes.append((1 - F.cosine_similarity(eo, tmpl).item()) >= eer_thr)  # True = caught
                imp_tot += 1
                imp_caught += _majority(imp_votes, vote_k)

            # replay attacker attempt: block of independently-sampled replays
            rep_votes = []
            for s in block:
                dr = _sample_delay(rng, REPLAY_DELAY)
                wr = _delayed_window(u, s, dr, rng, apply_distortion=True)
                rep_votes.append(wr is not None and (not replay_pass(*wr)))  # True = caught
            rep_tot += 1
            rep_caught += _majority(rep_votes, vote_k)

            # distance attacker attempt: block of amplitude-matched forgeries
            dist_votes = []
            for s in block:
                wf = _distance_window(u, s, 'corr', rng, all_users=users)
                dist_votes.append(wf is not None and (not distance_pass(*wf)))  # True = caught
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
    print('=' * 70)
    print('Majority-vote cascade vs. single-window cascade')
    print('=' * 70)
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


