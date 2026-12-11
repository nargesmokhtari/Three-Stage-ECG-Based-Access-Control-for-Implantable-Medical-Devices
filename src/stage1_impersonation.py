import random
import numpy as np
import torch.nn.functional as F
from .config import WINDOW_SIZE, MAX_WIN_USER, DATA_STORE
from .preprocessing import _windows

def gen_impersonation(train_u, val_u, test_u=None):
    print('\n[Stage 1] generating raw time-domain windows..')
    half = WINDOW_SIZE // 2
    out = {}
    for split, group in ([('train', train_u), ('val', val_u)] if test_u is None else [('test', test_u)]):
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
    DATA_STORE.setdefault('impersonation', {}).update(out)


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
