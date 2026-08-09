#!/usr/bin/env python3
from src.config import *
from src.preprocessing import *
from src.attack_simulation import *
from src.models import *
from src.datasets import *
from src.stage1_impersonation import *
from src.stage2_replay import *
from src.stage3_distance import *
from src.calibration import *
from src.gap_metrics import *
from src.joint_finetune import *

set_seed()
for _d in (OUTPUT_ROOT, SAVE_DIR, RESULTS_DIR):
    os.makedirs(_d, exist_ok=True)
print(f'Device {DEVICE} | time-domain backbone (1D-ResNet) | window {WINDOW_SIZE} samples x 2 leads')

users = load_users(DATASET_ROOTS, N_USERS, ELEMENTS)
assert len(users) >= 4, 'Not enough subjects loaded — check DATASET_ROOTS.'
train_u, val_u = split_users(users)

tr_ids = {u['user_id'] for u in train_u}; va_ids = {u['user_id'] for u in val_u}
assert tr_ids.isdisjoint(va_ids), f'train/val share subjects {tr_ids & va_ids}'
assert len(tr_ids) == len(train_u) and len(va_ids) == len(val_u), \
    'duplicate user_id basenames — disambiguate filenames.'
print(f'  user-disjoint OK: {len(tr_ids)} train ids, {len(va_ids)} val ids, 0 shared')

backbone = ECGTimeDomainBackbone().to(DEVICE)
print(f'  backbone params: {count_params(backbone):,}')

# Impersonation
gen_impersonation(train_u, val_u)
imp_head = train_impersonation(backbone)
r1   = eval_stage1(imp_head)
id_m = identification_metrics(imp_head)
torch.save(imp_head.backbone.state_dict(), os.path.join(SAVE_DIR, 'backbone_s1_shared.pt'))

# Replay 
gen_replay(train_u, val_u, 'replay', FRESH_DELAY, REPLAY_DELAY)
rep_head = train_replay(backbone, 'replay', ReplayHead, EPOCHS_REP, unfreeze_backbone=True)
rep_eval = eval_binary(rep_head, 'replay')
rep_pad  = binary_extra_metrics(rep_head, 'replay')
rep_base = xcorr_baseline(val_u, FRESH_DELAY, REPLAY_DELAY, REPLAY_LAG_THR, 'replay')

rep_best, rep_calib_results = calibrate_binary_threshold(rep_head, 'replay', target_genuine_pass=0.95)

# Distance bounding
gen_distance(train_u, val_u)
distance_head = train_replay(backbone, 'distance', DistanceHead, EPOCHS_DIST, unfreeze_backbone=True)
distance_eval = eval_binary(distance_head, 'distance')
distance_pad  = binary_extra_metrics(distance_head, 'distance')
distance_acimd = acimd_distance_baseline(val_u, calib_users=train_u)
distance_cnn_breakdown = cnn_distance_per_attack(distance_head, val_u)

# Joint multi-task fine-tuning
joint_model, imp_head_joint, rep_head_joint, distance_head_joint, joint_hist = \
    train_joint_multitask(backbone, epochs=EPOCHS_JOINT, loss_weights=LOSS_WEIGHTS)

print('\n[Stage 4] re-evaluating each task after joint balanced fine-tuning:')
r1_joint       = eval_stage1(imp_head_joint)
rep_eval_joint = eval_binary(rep_head_joint, 'replay')
dist_eval_joint = eval_binary(distance_head_joint, 'distance')
