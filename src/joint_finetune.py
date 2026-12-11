import os, json, math, copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from .config import DATA_STORE, DEVICE, PIN, LR, EPOCHS_JOINT, LOSS_WEIGHTS, PATIENCE, SAVE_DIR, TRIPLET_MARGIN
from .datasets import RawArrayDataset, PKSampler, _count_usable_classes, binary_loaders
from .models import AdvancedMultiTaskECG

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


def train_joint_multitask(backbone, imp_head, rep_head, distance_head, epochs=EPOCHS_JOINT, loss_weights=None, P=16, K=4):
    print( '\nSTAGE 4 — Joint multi-task fine-tuning (balanced loss)\n')
    loss_weights = loss_weights or LOSS_WEIGHTS
    model = AdvancedMultiTaskECG(copy.deepcopy(backbone)).to(DEVICE)
    model.impersonation_projector.load_state_dict(imp_head.projector.state_dict())
    model.replay_extra_conv.load_state_dict(rep_head.extra_conv.state_dict())
    model.replay_projector.load_state_dict(rep_head.projector.state_dict())
    model.distance_extra_conv.load_state_dict(distance_head.extra_conv.state_dict())
    model.distance_projector.load_state_dict(distance_head.projector.state_dict())

    imp_base = RawArrayDataset(DATA_STORE['impersonation']['train'])
    P_tr = min(P, _count_usable_classes(imp_base))
    imp_sampler = PKSampler(imp_base, P=P_tr, K=K)
    imp_loader = DataLoader(imp_base, batch_sampler=imp_sampler, num_workers=0, pin_memory=PIN)

    rep_tr, rep_va = binary_loaders('replay')
    dist_tr, dist_va = binary_loaders('distance')
    imp_va_base = RawArrayDataset(DATA_STORE['impersonation']['val'])
    val_sampler = PKSampler(imp_va_base, P=min(P, _count_usable_classes(imp_va_base)), K=K)
    # Fixed validation batches
    val_batches = list(val_sampler)
    imp_va = DataLoader(imp_va_base, batch_sampler=val_batches, num_workers=0)
    def validation_loss():
        model.eval()
        totals = []
        with torch.no_grad():
            for task, loader in [('impersonation', imp_va), ('replay', rep_va), ('distance', dist_va)]:
                total, n = 0., 0
                for x, y in loader:
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    out = model(x, task=task)
                    loss = (batch_hard_triplet_loss(out, y) if task == 'impersonation'
                            else F.binary_cross_entropy_with_logits(out, y.float()))
                    total += loss.item() * len(y); n += len(y)
                totals.append(total / max(n, 1))
        return sum(loss_weights[k] * v for k, v in zip(('imp', 'rep', 'dist'), totals))
    best, bad = math.inf, 0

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

        vl = validation_loss()
        hist['val'].append(vl)
        print(f'  validation joint loss {vl:.5f}')
        if vl < best:
            best, bad = vl, 0
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, 'joint_multitask.pt'))
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    model.load_state_dict(torch.load(os.path.join(SAVE_DIR, 'joint_multitask.pt'), map_location=DEVICE))
    with open(os.path.join(SAVE_DIR, 'joint_multitask_hist.json'), 'w') as f:
        json.dump(hist, f)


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
