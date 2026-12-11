import os
import json
from .config import (set_seed, reset_rng, SEED, OUTPUT_ROOT, SAVE_DIR, RESULTS_DIR, DATASET_ROOTS, N_USERS, ELEMENTS, DATA_STORE, FRESH_DELAY, REPLAY_DELAY, DEVICE, EPOCHS_IMP, EPOCHS_REP, EPOCHS_DIST, EPOCHS_JOINT, LOSS_WEIGHTS)
from .preprocessing import load_users, split_users
from .stage1_impersonation import gen_impersonation
from .stage2_replay import gen_replay
from .stage3_distance import gen_distance
from .models import ECGTimeDomainBackbone, ReplayHead, DistanceHead, count_all_params
from .training import train_impersonation, train_replay
from .joint_finetune import train_joint_multitask
from .extended_evaluation import run_extended_evaluation
from .paper_evaluation import tar_at_far, xcorr_baseline, identification_rank1, efficiency_report
from .plotting import plot_reports
from .evaluation import collect_identity_scores, collect_binary_scores, roc_summary, report_at_threshold


def run_experiment(epochs_imp=EPOCHS_IMP, epochs_rep=EPOCHS_REP,
                   epochs_dist=EPOCHS_DIST, epochs_joint=EPOCHS_JOINT, extended=True, plots=True, example_signals=False):
    set_seed()
    reset_rng(SEED)
    if os.path.exists(OUTPUT_ROOT) and os.listdir(OUTPUT_ROOT):
        raise FileExistsError(f"Choose an empty ECG_OUTPUT_ROOT: {OUTPUT_ROOT}")
    for path in (OUTPUT_ROOT, SAVE_DIR, RESULTS_DIR):
        os.makedirs(path, exist_ok=True)
    users = load_users(DATASET_ROOTS, N_USERS, ELEMENTS)
    train_u, val_u, test_u = split_users(users)
    with open(os.path.join(RESULTS_DIR, 'subject_split.json'), 'w') as f:
        json.dump({k: [u['user_id'] for u in v] for k, v in
                   [('train', train_u), ('val', val_u), ('test', test_u)]}, f, indent=2)
    DATA_STORE.clear()
    gen_impersonation(train_u, val_u)
    gen_replay(train_u, val_u, 'replay', FRESH_DELAY, REPLAY_DELAY)
    gen_distance(train_u, val_u)
    assert all(set(v) == {'train', 'val'} for v in DATA_STORE.values())
    backbone = ECGTimeDomainBackbone().to(DEVICE)
    print('Backbone parameters:', count_all_params(backbone))
    imp_head = train_impersonation(backbone, epochs=epochs_imp)
    rep_head = train_replay(imp_head.backbone, 'replay', ReplayHead, epochs_rep, unfreeze_backbone=True)
    distance_head = train_replay(imp_head.backbone, 'distance', DistanceHead, epochs_dist, unfreeze_backbone=True)
    joint_model, imp_head_joint, rep_head_joint, distance_head_joint, joint_hist = train_joint_multitask(
        imp_head.backbone, imp_head, rep_head, distance_head, epochs=epochs_joint, loss_weights=LOSS_WEIGHTS)
    print('Joint model actual unique parameter count:', count_all_params(joint_model))


    heads = {'impersonation': imp_head_joint, 'replay': rep_head_joint, 'distance': distance_head_joint}
    thresholds = {}
    val_scores = {}
    for task, head in heads.items():
        y, scores = (collect_identity_scores(head, 'val') if task == 'impersonation'
                     else collect_binary_scores(head, task, 'val'))
        val_scores[task] = (y, scores)
        thresholds[task] = roc_summary(y, scores)['eer_threshold']
    with open(os.path.join(RESULTS_DIR, 'validation_thresholds.json'), 'w') as f:
        json.dump(thresholds, f, indent=2)

    # Held-out test evaluation
    reset_rng(SEED + 100)
    gen_impersonation([], [], test_u=test_u)
    gen_replay([], [], 'replay', FRESH_DELAY, REPLAY_DELAY, test_u=test_u)
    gen_distance([], [], test_u=test_u)
    results = {}
    test_scores = {}
    for task, head in heads.items():
        y, scores = (collect_identity_scores(head, 'test') if task == 'impersonation'
                     else collect_binary_scores(head, task, 'test'))
        test_scores[task] = (y, scores)
        results[task] = report_at_threshold(y, scores, thresholds[task])
        print(task, results[task])
    with open(os.path.join(RESULTS_DIR, 'test_metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)
    paper = {
        'efficiency': efficiency_report(joint_model, heads),
        'identity_rank1': identification_rank1(imp_head_joint, test_u),
        'operating_points': {task: tar_at_far(val_scores[task], test_scores[task]) if task == 'impersonation'
                             else tar_at_far((val_scores[task][0], -val_scores[task][1]),
                                             (test_scores[task][0], -test_scores[task][1]), genuine_label=0)
                             for task in heads},
        'replay_baseline': xcorr_baseline(results['replay'])
    }
    with open(os.path.join(RESULTS_DIR, 'paper_metrics.json'), 'w') as f:
        json.dump(paper, f, indent=2, allow_nan=False)
    reports = run_extended_evaluation(heads, val_u, test_u, thresholds, RESULTS_DIR) if extended else None
    if plots:
        plot_reports(val_scores, test_scores, results, paper, reports, SAVE_DIR, RESULTS_DIR,
                     DATA_STORE['replay']['val'] if example_signals else None)
    return results
