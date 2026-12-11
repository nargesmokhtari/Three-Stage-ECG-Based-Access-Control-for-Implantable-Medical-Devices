import numpy as np
from .evaluation import collect_binary_scores


def stringent_far_table(head, name, target_fars=(1e-2, 1e-3, 1e-4)):
    yv, sv = collect_binary_scores(head, name, 'val')
    yt, st = collect_binary_scores(head, name, 'test')
    val_attack = np.sort(sv[yv == 1])
    attack, genuine = st[yt == 1], st[yt == 0]
    if not len(val_attack) or not len(attack) or not len(genuine):
        raise ValueError('Both classes are required for FAR evaluation')
    rows = []
    for target in target_fars:
        k = min(int(np.floor(target*len(val_attack))), len(val_attack)-1)
        thr = float(val_attack[k])
        far = float(np.mean(attack < thr))
        rows.append(dict(target_far=target, threshold=thr,
                         validation_far=float(np.mean(val_attack < thr)),
                         test_far=far, test_tar=float(np.mean(genuine < thr)),
                         test_attack_n=int(len(attack)), test_genuine_n=int(len(genuine)),
                         validation_attack_n=int(len(val_attack)),
                         test_resolution=1/len(attack),
                         below_test_resolution=bool(target < 1/len(attack)),
                         below_validation_resolution=bool(target < 1/len(val_attack))))
    return rows


def stringent_far_report(rep_head, distance_head):
    return {'replay': stringent_far_table(rep_head, 'replay'),
            'distance': stringent_far_table(distance_head, 'distance')}
