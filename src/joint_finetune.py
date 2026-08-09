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
from .datasets import RawArrayDataset, binary_loaders
from .stage1_impersonation import _count_usable_classes, batch_hard_triplet_loss, PKSampler
from .models import AdvancedMultiTaskECG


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


def train_joint_multitask(backbone, epochs=EPOCHS_JOINT, loss_weights=None, P=16, K=4):
    print('\n' + '=' * 60 + '\nSTAGE 4 — Joint multi-task fine-tuning (balanced loss)\n' + '=' * 60)
    loss_weights = loss_weights or LOSS_WEIGHTS
    model = AdvancedMultiTaskECG(backbone).to(DEVICE)

    imp_base = RawArrayDataset(DATA_STORE['impersonation']['train'])
    P_tr = min(P, _count_usable_classes(imp_base))
    imp_sampler = PKSampler(imp_base, P=P_tr, K=K)
    imp_loader = DataLoader(imp_base, batch_sampler=imp_sampler, num_workers=0, pin_memory=PIN)

    rep_tr, _ = binary_loaders('replay')
    dist_tr, _ = binary_loaders('distance')

    opt = optim.Adam(model.parameters(), lr=LR * 0.3)     # gentle joint LR: backbone already pretrained
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    steps_per_epoch = len(imp_sampler)
    rep_iter = _cycle(rep_tr)
    dist_iter = _cycle(dist_tr)

    print(f'  steps/epoch {steps_per_epoch} | weights {loss_weights}')
    hist = {'total': [], 'imp': [], 'rep': [], 'dist': []}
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

    torch.save(model.state_dict(), os.path.join(SAVE_DIR, 'joint_multitask.pt'))
    json.dump(hist, open(os.path.join(SAVE_DIR, 'joint_multitask_hist.json'), 'w'))
    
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


