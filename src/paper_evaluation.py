import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_curve
from .config import DATA_STORE, WINDOW_SIZE, DEVICE, BATCH_SIZE, REPLAY_LAG_THR
from .evaluation import report_at_threshold
from .models import count_all_params


def tar_at_far(val, test, targets=(0.01, 0.001), genuine_label=1):
    yv, sv = map(np.asarray, val)
    yt, st = map(np.asarray, test)
    impostors = np.sort(sv[yv != genuine_label])[::-1]
    ti, tg = st[yt != genuine_label], st[yt == genuine_label]
    if not len(impostors) or not len(ti) or not len(tg):
        raise ValueError('Both genuine and impostor trials are required')
    rows = []
    for target in targets:
        k = min(int(np.floor(target * len(impostors))), len(impostors)-1)
        threshold = float(np.nextafter(float(impostors[k]), np.inf))
        rows.append(dict(target_far=target, acceptance_threshold=threshold,
                         validation_far=float(np.mean(impostors >= threshold)),
                         test_far=float(np.mean(ti >= threshold)),
                         test_tar=float(np.mean(tg >= threshold)),
                         validation_impostor_n=len(impostors), test_impostor_n=len(ti),
                         test_genuine_n=len(tg), test_resolution=1/len(ti),
                         below_test_resolution=bool(target < 1/len(ti))))
    return rows


def replay_lag_scores(items):
    labels, scores = [], []
    for x, y, label in items:
        xc = np.correlate(x - np.mean(x), y - np.mean(y), mode='full')
        scores.append(abs(int(np.argmax(xc)) - (len(x)-1)) if np.any(xc) else 0)
        labels.append(label)
    return np.asarray(labels), np.asarray(scores, dtype=float)


def xcorr_baseline(cnn_test=None):
    val = replay_lag_scores(DATA_STORE['replay']['val'])
    test = replay_lag_scores(DATA_STORE['replay']['test'])
    fpr, tpr, thresholds = roc_curve(*val, drop_intermediate=False)
    # Balanced accuracy on validation; ties favor stricter rejection.
    index = int(np.argmax(tpr-fpr))
    threshold = float(thresholds[index])
    if not np.isfinite(threshold):
        threshold = float(np.max(val[1])+1)
    out = {'calibration': 'maximum validation balanced accuracy',
           'calibrated': report_at_threshold(*test, threshold),
           'legacy_fixed_80_samples': report_at_threshold(*test, REPLAY_LAG_THR),
           'test_n': int(len(test[0]))}
    if cnn_test is not None:
        out['cnn_same_test_trials'] = cnn_test
    return out


@torch.inference_mode()
def identification_rank1(head, users, enrollment_n=8):
    device = next(head.parameters()).device
    head.eval()
    templates, probes, labels = [], [], []
    for u in users:
        half = WINDOW_SIZE//2
        starts = sorted(set(int(p)-half for p in u['r_peaks']
                            if half <= p <= min(len(u['x_lead']), len(u['y_lead']))-half))
        if len(starts) <= enrollment_n:
            continue
        enrolled = starts[:enrollment_n]
        query = [s for s in starts[enrollment_n:] if s >= enrolled[-1]+WINDOW_SIZE][:100]
        if not query:
            continue
        def embed(indices):
            arr = np.asarray([[u['x_lead'][s:s+WINDOW_SIZE],u['y_lead'][s:s+WINDOW_SIZE]] for s in indices],dtype=np.float32)
            return torch.cat([head(torch.from_numpy(a).to(device)).cpu() for a in np.array_split(arr, max(1,int(np.ceil(len(arr)/BATCH_SIZE))))])
        labels.extend([len(templates)]*len(query))
        templates.append(F.normalize(embed(enrolled).mean(0),dim=0))
        probes.append(embed(query))
    if len(templates)<2:
        return {'rank1': None, 'n_subjects': len(templates), 'n_probes': len(labels), 'reason': 'Insufficient disjoint R-peak enrollment/probe windows'}
    prediction = (torch.cat(probes) @ torch.stack(templates).T).argmax(1)
    return {'rank1': float((prediction == torch.tensor(labels)).float().mean()),
            'n_subjects': len(templates), 'n_probes': len(labels), 'enrollment_windows': enrollment_n}


@torch.inference_mode()
def efficiency_report(model, heads, warmup=5, repeats=50):
    if repeats < 1 or warmup < 0:
        raise ValueError('Invalid benchmark iterations')
    model.eval()
    device = next(model.parameters()).device
    x = torch.zeros(1,2,WINDOW_SIZE,device=device)
    def sync():
        if device.type == 'cuda': torch.cuda.synchronize(device)
    def latency(fn):
        for _ in range(warmup): fn(x)
        sync(); start = time.perf_counter()
        for _ in range(repeats): fn(x)
        sync()
        return (time.perf_counter()-start)*1000/repeats
    components = {'backbone': count_all_params(model.backbone),
                  'identity_projector': count_all_params(model.impersonation_projector),
                  'replay_head': count_all_params(model.replay_extra_conv)+count_all_params(model.replay_projector),
                  'distance_head': count_all_params(model.distance_extra_conv)+count_all_params(model.distance_projector)}
    return {'device': str(device), 'device_name': torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU',
            'torch_version': str(torch.__version__), 'cpu_threads': torch.get_num_threads(),
            'batch_size': 1, 'warmup': warmup, 'repeats': repeats,
            'component_parameters': components, 'total_unique_parameters': count_all_params(model),
            'parameter_storage_bytes': sum(p.numel()*p.element_size() for p in model.parameters()),
            'latency_ms': {k: latency(fn) for k,fn in {'backbone':model.backbone, **heads}.items()}}
