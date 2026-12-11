import numpy as np
import torch
import torch.nn.functional as F
from .config import WINDOW_SIZE, FRESH_DELAY, REPLAY_DELAY, SEED, DEVICE
from .preprocessing import _windows
from .stage2_replay import _delayed_window, _sample_delay
from .stage3_distance import _copresent_window, _distance_window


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


def serial_pipeline(records, thresholds, vote_n=1):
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


def cascade_operating_curve(val_records,test_records,targets=(0.90,0.99,0.999)):
    rows=[]
    for target in targets:
        thresholds=cascade_thresholds(val_records,target)
        row=serial_pipeline(test_records,thresholds)
        row.update(target=target,thresholds=thresholds.tolist())
        rows.append(row)
    return rows


def majority_vote_comparison(val_records,test_records,target=0.90,vote_n_list=(1,3,5,7)):
    thresholds=cascade_thresholds(val_records,target)
    return [dict(serial_pipeline(test_records,thresholds,n),target=target,thresholds=thresholds.tolist())
            for n in vote_n_list]
