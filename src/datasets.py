import random
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from .config import DATA_STORE, BATCH_SIZE, PIN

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
