import os, json, math, copy, random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from .config import DATA_STORE, DEVICE, BATCH_SIZE, PIN, LR, EPOCHS_IMP, PATIENCE, SAVE_DIR, SEED
from .datasets import TripletDataset, binary_loaders
from .models import ImpersonationHead, TripletLoss, count_params

def _set_backbone_grad(head, flag):
    for p in head.backbone.parameters():
        p.requires_grad = flag


def train_impersonation(backbone, epochs=EPOCHS_IMP):
    print( '\nSTAGE 1 — Impersonation (triplet loss)\n' )
    head = ImpersonationHead(backbone).to(DEVICE)
    crit = TripletLoss()
    opt  = optim.Adam(head.parameters(), lr=LR)
    sch  = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tr = DataLoader(TripletDataset(DATA_STORE['impersonation']['train']),
                    BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=PIN)
    va = DataLoader(TripletDataset(DATA_STORE['impersonation']['val']),
                    BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=PIN)
    state = random.getstate()
    try:
        random.seed(SEED + 11)
        va = DataLoader(list(va.dataset), BATCH_SIZE, shuffle=False, num_workers=0)
    finally:
        random.setstate(state)
    print(f'  params: {count_params(head):,} | train {len(tr.dataset)} val {len(va.dataset)}')

    hist, best, bad = {'train': [], 'val': []}, math.inf, 0
    for ep in range(1, epochs + 1):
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
    with open(os.path.join(SAVE_DIR, 'stage1_hist.json'), 'w') as f:
        json.dump(hist, f)
    head.load_state_dict(torch.load(os.path.join(SAVE_DIR, 'stage1.pt'),
                                    map_location=DEVICE))
    torch.save(backbone.state_dict(), os.path.join(SAVE_DIR, 'backbone_s1.pt'))
    return head


def train_replay(backbone, name, HeadClass, epochs, unfreeze_backbone, data_name=None):
    data_name = data_name or name
    print( f'\nSTAGE — {name} (binary)\n')

    bb = copy.deepcopy(backbone)
    head = HeadClass(bb).to(DEVICE)

    _set_backbone_grad(head, unfreeze_backbone)
    crit = nn.BCEWithLogitsLoss()
    if unfreeze_backbone:
        opt = optim.Adam([
            {'params': head.backbone.parameters(), 'lr': LR * 0.1},
            {'params': list(head.extra_conv.parameters()) + list(head.projector.parameters())}], lr=LR)
    else:
        opt = optim.Adam(filter(lambda p: p.requires_grad, head.parameters()), lr=LR)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    tr, va = binary_loaders(data_name)
    print(f'  trainable: {count_params(head):,}')

    hist, best, bad = {'train': [], 'val': [], 'acc': []}, math.inf, 0
    for ep in range(1, epochs + 1):
        head.train(); tot = 0.0
        if not unfreeze_backbone:
            head.backbone.eval()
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
    with open(os.path.join(SAVE_DIR, f'{name}_hist.json'), 'w') as f:
        json.dump(hist, f)
    head.load_state_dict(torch.load(os.path.join(SAVE_DIR, f'{name}.pt'),
                                    map_location=DEVICE))
    return head
