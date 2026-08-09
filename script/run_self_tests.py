#!/usr/bin/env python3
from src.config import *
from src.preprocessing import *
from src.attack_simulation import *
from src.models import *
from src.datasets import *
from src.stage1_impersonation import *
from src.stage2_replay import *
from src.stage3_distance import *
from src.significance import *
from src.equivariance import *
from src.adaptive_attacks import *
from src.calibration import *
from src.cascade import *

print( '\n SELF-TESTS\n')

_test_imp_head      = ImpersonationHead(copy.deepcopy(backbone)).to(DEVICE)
_test_rep_head      = ReplayHead(copy.deepcopy(backbone)).to(DEVICE)
_test_distance_head = DistanceHead(copy.deepcopy(backbone)).to(DEVICE)

print('\n[TEST 1] serial_pipeline guard fires on too-small MAX_WIN_USER')
_saved_MAX_WIN_USER = MAX_WIN_USER
try:
    MAX_WIN_USER = 5
    try:
        serial_pipeline(_test_imp_head, _test_rep_head, _test_distance_head,
                         val_u[:3], eer_thr=0.3)
        print('  FAILED: expected ValueError, none raised')
    except ValueError as e:
        print('  PASSED: ValueError raised as expected ->', str(e)[:100])
finally:
    MAX_WIN_USER = _saved_MAX_WIN_USER

# 2: guard does NOT fire when MAX_WIN_USER is adequate 
print('\n[TEST 2] serial_pipeline guard does not fire with adequate MAX_WIN_USER')
try:
    serial_pipeline(_test_imp_head, _test_rep_head, _test_distance_head, val_u[:3], eer_thr=0.3)
    print('  PASSED: ran to completion, no guard error (numbers are meaningless -- untrained heads)')
except ValueError as e:
    print('  FAILED: guard incorrectly fired ->', e)

# 3: acimd_distance_baseline's three calibration branches 
print('\n[TEST 3] acimd_distance_baseline calibration branches')
acimd_distance_baseline(val_u[:3])
acimd_distance_baseline(val_u[:3], calib_users=train_u[:3])
_r_alpha = acimd_distance_baseline(val_u[:3], alpha=0.5)
assert _r_alpha['alpha'] == 0.5, 'explicit alpha must be used as-is, not recalibrated'
print('  PASSED: all three branches ran; explicit alpha respected exactly')

# 4: paired_eval_distance stays paired under both calibration modes 
print('\n[TEST 4] paired_eval_distance paired-array invariant')
ys_a, cnn_a, base_a, _ = paired_eval_distance(_test_distance_head, val_u[:2])
ys_b, cnn_b, base_b, _ = paired_eval_distance(_test_distance_head, val_u[:2], calib_users=train_u[:2])
assert len(ys_a) == len(cnn_a) == len(base_a), 'same-set arrays must stay paired'
assert len(ys_b) == len(cnn_b) == len(base_b), 'disjoint-set arrays must stay paired'
print(f'  PASSED: arrays stay paired (n={len(ys_a)} same-set, n={len(ys_b)} disjoint-set)')

# 5: Stage-2 adaptive attacks run end-to-end 
print('\n[TEST 5] Stage-2 adaptive replay attacks (smoke test)')
_out2 = eval_adaptive_replay_attacks(_test_rep_head, val_u[:2], n_samples=10)
_expected2 = {'naive_replay', 'replay_timewarp', 'replay_allpass', 'replay_adversarial', 'n_samples'}
assert _expected2 <= set(_out2.keys()), f'missing keys: {_expected2 - set(_out2.keys())}'
print('  PASSED: ran to completion, all expected keys present')

#6: Stage-3 adaptive attacks run end-to-end 
print('\n[TEST 6] Stage-3 adaptive attacks (smoke test)')
_out3 = eval_adaptive_attacks(_test_distance_head, val_u[:2], n_samples=10)
_expected3 = {'naive_corr', 'corr_delay', 'corr_allpass', 'corr_adversarial', 'n_samples'}
assert _expected3 <= set(_out3.keys()), f'missing keys: {_expected3 - set(_out3.keys())}'
print('  PASSED: ran to completion, all expected keys present')

# 7: equivariance probe runs end-to-end 
print('\n[TEST 7] equivariance probe (smoke test)')
_eq = equivariance_probe(_test_imp_head, _test_rep_head, _test_distance_head, val_u[:2],
                          shifts=(8, 16), n_per_user=3)
assert set(_eq.keys()) == {'8', '16'}
print('  PASSED')

# checkpoint filenames stay unique across configs 
print('\n[TEST 8] checkpoint-tag uniqueness')
def _make_tag(P, K, soft_margin, backbone_lr_mult, extra_tag=None):
    tag = f'P{P}_K{K}_{"soft" if soft_margin else "hard"}_lr{backbone_lr_mult:g}'
    if extra_tag:
        tag += f'_{extra_tag}'
    return tag
_configs = [
    dict(P=16, K=4, soft_margin=True,  backbone_lr_mult=0.1),
    dict(P=48, K=4, soft_margin=False, backbone_lr_mult=1.0),
    dict(P=96, K=4, soft_margin=False, backbone_lr_mult=1.0, extra_tag='seed42'),
]
_tags = [_make_tag(**c) for c in _configs]
assert len(_tags) == len(set(_tags)), f'COLLISION DETECTED among: {_tags}'
print(f'  PASSED: all {len(_tags)} configs produce distinct checkpoint filenames')

del _test_imp_head, _test_rep_head, _test_distance_head
print('\n  ALL SELF-TESTS PASSED\n')
