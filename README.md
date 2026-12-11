[# Access Control for Implantable Medical Devices Using ECG Biometric

A three-stage ECG biometric authentication pipeline for implantable medical devices (IMDs) that defends against **impersonation**, **replay**, and **distance (proximity)** attacks within a single deep-learning cascade.

Each stage shares one lightweight depthwise-separable 1D-ResNet backbone. **Invariance scheduling** controls whether Global Average Pooling (GAP) is applied per stage: Stage 1 (impersonation) applies GAP for a translation-invariant identity embedding, while Stages 2 and 3 (replay / distance) omit GAP to preserve the raw inter-lead timing structure that freshness and proximity decisions depend on.

Evaluated on 199 subjects from the E-HOL-03-0202-003 Holter database, the learned Stage 3 head detects an amplitude-matched forgery attack (`y = g·x + n`) that defeats a correlation-only proximity check (e.g. ACIMD's Walsh–Hadamard bound) in 100% of trials, while catching the same forgery in ~99.95% of trials — because correlation alone is provably invariant to signal rescaling.

## Pipeline overview

```
ECG acquisition → Pan-Tompkins preprocessing → windowing → raw two-lead (2×W) representation
        │
        ▼
  Stage 1: Impersonation (GAP, triplet loss)  ──fail──▶ deny access
        │ pass
        ▼
  Stage 2: Replay (no GAP, binary head)       ──fail──▶ deny access
        │ pass
        ▼
  Stage 3: Distance bounding (no GAP, binary) ──fail──▶ deny access
        │ pass
        ▼
    grant access
```

A stage is only reached if the preceding stage passes (serial gating).

## Repository structure

This repository intentionally includes **only the code paths behind results reported in the paper** — exploratory analyses that were run but not published (McNemar significance tests, an equivariance probe, extra AUPR/ablation metrics, and additional Stage-2 baselines) have been removed to keep the codebase aligned with the manuscript.

```
ecg-imd-auth/
├── src/
│   ├── config.py                   # global constants, paths, seeding
│   ├── preprocessing.py            # zero-phase Butterworth + Pan-Tompkins R-peak detection
│   ├── attack_simulation.py        # hardware-distortion realism layer (noise/clip/LPF)
│   ├── models.py                   # shared 1D-ResNet backbone + stage heads
│   ├── datasets.py                 # in-memory raw-window PyTorch datasets/loaders
│   ├── stage1_impersonation.py     # Stage 1: triplet-loss identity embedding (batch-hard mining)
│   ├── stage2_replay.py            # Stage 2: inter-lead delay simulation + lag-threshold baseline
│   ├── stage3_distance.py          # Stage 3: inter-lead correlation-decay simulation + ACIMD baseline
│   ├── calibration.py              # principled threshold calibration (BPCER/APCER sweep)
│   ├── joint_finetune.py           # joint multi-task fine-tuning, balanced loss
│   ├── cascade.py                  # serial pipeline, cascade operating curve, majority-vote
│   ├── adaptive_attacks.py         # phase-aware / adaptive attackers for Stage 2 & 3 *
│   ├── stringent_far.py            # Stage 2/3 robustness at FAR=1%/0.1% *
│   ├── acimd_fair_comparison.py    # matched-operating-point comparison vs. ACIMD
│   └── plotting.py                 # training curves, ROC curves, confusion matrices
├── scripts/
│   ├── run_self_tests.py           # correctness/wiring smoke tests (not accuracy tests)
│   ├── train_pipeline.py           # load data → train Stage 1/2/3 → joint fine-tuning
│   ├── run_cascade.py              # end-to-end cascade operating curve + majority-vote
│   ├── run_acimd_fair_comparison.py
│   └── run_stringent_far.py
├── requirements.txt
├── LICENSE
└── .gitignore
```

\* `adaptive_attacks.py` and `stringent_far.py` each contain a few extra
operating points / attack variants beyond what the paper reports (e.g. an
additional FAR=1e-4 point, and a few adaptive-attack variants beyond
*drifting-delay* / *phase-offset*). Only their paper-reported outputs are
referenced from the scripts above; the extra functions are dead code kept
for reference and can be deleted if you want a stricter 1:1 match with the
manuscript.

## Dataset

This project uses the **E-HOL-03-0202-003** Holter ECG dataset (199 usable subjects, three pseudo-orthogonal leads, 200 Hz, 24-hour recordings), from the [THEW project](http://thew-project.org/database/e-hol-03-0202-003.html). The dataset is not redistributed in this repository — download it separately and point `ECG_DATASET_ROOT` at the local copy (see below).

## Installation

```bash
git clone https://github.com/<your-username>/ecg-imd-auth.git
cd ecg-imd-auth
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

A CUDA-capable GPU is recommended for training but not required.

## Configuration

All paths are configurable via environment variables (see `src/config.py` for defaults):

```bash
export ECG_DATASET_ROOT=/path/to/E-HOL-03-0202-003   # raw .ecg/.ann files
export ECG_OUTPUT_ROOT=./data/processed
export ECG_SAVE_DIR=./checkpoints
export ECG_RESULTS_DIR=./results
```

## Usage

Run the smoke tests first to verify the environment and data loading are wired correctly:

```bash
python -m scripts.run_self_tests
```

Train the full pipeline (Stage 1 → Stage 2 → Stage 3 → joint fine-tuning):

```bash
python -m scripts.train_pipeline
```

Additional analyses (run after training, using the checkpoints produced above):

```bash
python -m scripts.run_cascade                  # end-to-end cascade + majority-vote tables
python -m scripts.run_acimd_fair_comparison     # matched-operating-point comparison vs. ACIMD
python -m scripts.run_stringent_far             # FAR = 1% / 0.1% robustness tables
```

## Method summary

| Stage | Task | GAP | Loss | Key property preserved |
|---|---|---|---|---|
| 1 | Impersonation | Yes | Triplet | Translation invariance (identity survives window phase) |
| 2 | Replay | No | Binary cross-entropy | Inter-lead timing shift |
| 3 | Distance bounding | No | Binary cross-entropy | Inter-lead correlation structure |

The shared backbone is a 1D depthwise-separable ResNet (≈180K parameters); each binary head adds ≈118K parameters, for ≈417K unique parameters in total.

](https://github.com/nargesmokhtari/nargesmokhtari.github.io)
