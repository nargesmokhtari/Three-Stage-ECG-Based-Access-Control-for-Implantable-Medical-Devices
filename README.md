# Three-Stage ECG-Based Access Control for Implantable Medical Devices

A research prototype for ECG-based identity verification, replay detection, and proximity verification using a lightweight depthwise-separable 1D CNN and task-specific heads with invariance scheduling.

## Scope

This repository provides the training and held-out evaluation pipeline in Python and Jupyter. Synthetic CPU tests cover the primary pipeline, additional evaluation functions, and an integrated run including plots and report generation; training on the Holter dataset, GPU execution, and reproduction of manuscript results have not been verified. No real-data performance is reported here.

## Method

```mermaid
flowchart TD
    A[Two-lead ECG: 2 × 400] --> B[Depthwise-separable 1D CNN]
    B --> C[Identity: GAP + 64D embedding]
    B --> D[Replay: temporal features]
    B --> E[Proximity: temporal + FFT features]
    C --> F[Triplet loss]
    D --> G[Binary cross-entropy]
    E --> H[Binary cross-entropy]
```

The conceptual access-control system uses serial checks: identity, freshness, and proximity must all pass. The three heads are evaluated individually and in a simulated serial cascade after joint fine-tuning.

| Stage | Objective | Representation | Loss |
| --- | --- | --- | --- |
| 1 | Identity verification | Global average pooling, normalized 64-dimensional embedding | Triplet loss (margin 0.3) |
| 2 | Replay detection | Temporal features, pooled to length 4 | Binary cross-entropy |
| 3 | ECG-based proximity verification | Temporal features plus normalized FFT lag and peak correlation magnitude | Binary cross-entropy |

### Architecture and parameter counts

A strided convolution (2 → 32 channels), followed by three depthwise-separable residual blocks (32 → 64 → 128 → 256), maps each input to a `256 × 25` feature sequence. Counts below are computed directly from the PyTorch model; they are not latency or deployment measurements.

| Component | Parameters |
| --- | ---: |
| Shared backbone | 180,192 |
| Identity projector only | 41,152 |
| Replay head only | 118,273 |
| Proximity head only (including FFT features) | 118,401 |
| Joint model, total unique parameters | 458,018 |

The joint total differs from the manuscript's stated 416,738; the manuscript's sum excludes the identity projector and the 128 extra weights introduced by the FFT inputs. Reconcile this count with the actual manuscript-producing model before publication.

## Dataset and protocol

The E-HOL-03-0202-003 Holter ECG database (THEW/IDEAL) is sampled at 200 Hz. Raw recordings are not distributed. Obtain authorized access under the database's data-use terms.

- 199 usable subjects; first 50,000 samples per lead, two leads, 400-sample windows.
- Subject-level partitions: 139 training, 29 validation, and 31 test (seed 42). No shared identities.
- Fourth-order Butterworth bandpass (0.5–40 Hz), zero-phase filtering; R-peak-centered identity windows, fixed-position replay/proximity windows.
- Adam, base learning rate 1e-3; the sequential binary stages use a 0.1× backbone learning rate. Cosine scheduling and validation-based early stopping (patience 10).
- Joint fine-tuning initializes the task heads from sequential checkpoints and the shared trunk from the Stage 1 checkpoint; weighted losses 1.0, 1.0, 0.5. The checkpoint initialization and FFT feature normalization are specified in the source code.
- Validation selects checkpoints and decision thresholds. Test windows are generated only after training and threshold calibration. Test AUC/EER are descriptive ROC metrics; test accuracy and F1 use validation-selected thresholds.

## Getting started

Use Python 3.11 or 3.12 and a compatible PyTorch installation. CUDA is recommended for real-data training; CPU synthetic tests do not require CUDA. Dependency ranges are specified in `requirements.txt`; they are not a fully locked or GPU-validated environment.

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m script.train_pipeline --data-root /path/to/authorized/ecg --output-root ./ecg_run_01
```

Alternatively, upload `notebooks/ECG_IMD.ipynb` to Kaggle or Jupyter, set `ECG_DATA_ROOT` and a fresh `ECG_OUTPUT_ROOT` in the initial configuration cell, and run sequentially. The notebook is self-contained and generated from the same modules (including extended evaluation and plotting). After editing modules, regenerate it with `python -m script.build_notebook`.

The CLI refuses a nonempty output directory. Output files include checkpoints and training histories, `results/subject_split.json`, `results/validation_thresholds.json`, and `results/test_metrics.json`. The subject split manifest, recordings, and checkpoints should remain private. Report only authorized aggregate results.

## Repository structure

```text
.
├── notebooks/ECG_IMD.ipynb
├── src/
│   ├── config.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── datasets.py
│   ├── attack_simulation.py
│   ├── stage1_impersonation.py
│   ├── stage2_replay.py
│   ├── stage3_distance.py
│   ├── training.py
│   ├── joint_finetune.py
│   ├── evaluation.py
│   ├── paper_evaluation.py
│   ├── plotting.py
│   ├── acimd_fair_comparison.py
│   ├── proximity_comparison.py
│   ├── cascade.py
│   ├── adaptive_attacks.py
│   ├── stringent_far.py
│   ├── extended_evaluation.py
│   └── pipeline.py
├── script/
│   ├── train_pipeline.py
│   └── build_notebook.py
├── tests/
│   ├── test_primary.py
│   ├── test_extended.py
│   └── test_paper_evaluation.py
├── docs/REPRODUCIBILITY.md
├── .github/workflows/tests.yml
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

## Additional evaluation

The default run produces `acimd_fair_comparison.json`, `proximity_comparison.json`, `cascade.json`, `majority_vote.json`, `adaptive_attacks.json`, and `stringent_far.json` under the private results directory. Use `--primary-only` or `run_experiment(extended=False)` to skip these analyses.

- **ACIMD comparison:** shared offline trials, stacked Walsh–Hadamard baseline (6 s context) versus CNN (2 s input), thresholds selected to match target genuine acceptance on validation subjects. Test acceptance may differ from the target. The proximity comparison additionally reports CNN-only, correlation-only and hybrid decisions by scenario.
- **Cascade:** disjoint enrollment/evaluation windows within each subject; validation-only per-stage genuine-pass thresholds at 90%, 99%, and 99.9%; test access, FRR, and majority voting (1, 3, 5, 7 windows). Worst-stage attack success is a conservative stage-specific measure, not a measured full-system attack success. Conditional cascade attack scores assume the other stages use genuine inputs. The simulated stages receive task-specific windows, not a single physical live device transaction.
- **Adaptive attacks:** offline structured and query-based evaluations use fixed validation thresholds and held-out subjects. No live device interface is included.
- **Stringent FAR:** targets 1e-2, 1e-3, 1e-4; empirical test FAR/TAR and measurement resolution. Overlapping windows are dependent, so zero observed false accepts do not establish a clinical safety bound.

Performance must be measured using the specified subject partition and fixed thresholds.

## Manuscript metrics and figures

The default run also writes `results/paper_metrics.json`:

- **Efficiency:** measured CPU or CUDA latency of the joint model's backbone and individual task paths; per-component and unique parameter counts. Batch size 1, 5 warm-up runs, 50 measured runs with CUDA synchronization when applicable. This is inference timing, not physical-device or energy benchmarking.
- **Identity verification:** validation-calibrated TAR at target FAR 1% and 0.1%, actual held-out FAR/TAR and trial counts, plus optional rank-1 identification using temporally separated enrollment and query R-peak windows. Rank-1 is supplementary and may be unavailable for insufficient windows.
- **Replay baseline:** the cross-correlation peak-lag method, applied to the exact same validation and test windows as the CNN. The threshold is chosen by maximum validation balanced accuracy. The fixed 80-sample threshold is reported separately for comparison.
- **Operating points:** validation-calibrated FAR targets for all three tasks. Binary scores are converted to acceptance scores; observed test FAR can differ from target FAR. Correlated windows limit statistical confidence.

Plots in `results/figures/` include training curves, held-out ROC curves, test confusion matrices at validation-selected thresholds, validation calibration curves, component counts and measured latency, proximity comparison and robustness (the latter two require extended evaluation). Use `--no-plots` to disable plotting. The `--example-signals` flag opts in to private example ECG waveforms; do not publish them without permission. `--primary-only` skips extended evaluations but retains the manuscript metrics and primary plots. See [the reproduction map](docs/REPRODUCIBILITY.md) for table coverage and differences from the manuscript. Plots are regenerated from measurements, not hard-coded manuscript values.

## Verification

```bash
python -m compileall -q src script tests
python -m unittest discover -s tests -v
```

Nine CPU tests cover the deterministic 139/29/31 split, model and FFT shapes, ROC calculation, FAR calibration (including ties), lag baseline, benchmark counts, extended evaluations, and end-to-end one-epoch synthetic training/calibration/test runs using 12 simulated subject records. The integrated test generates all ten JSON reports and eight figures, with attack sample counts reduced for CI. Synthetic runs bypass Holter IO and the exact-199 cohort constraint. Synthetic scores are not real ECG results and are not reported here. The tested environment used PyTorch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, and scikit-learn 1.8.0, and Matplotlib 3.10.8. The proposed dependency ranges may require adjustment for a particular GPU environment.

## Results and limitations

Real-data reproduction is pending. The implementation is a research simulation of ECG-based proximity under a modeled inter-lead relationship, not a physical RF distance bound. It has not been validated on implanted devices or for clinical use and must not be used to control actual medical devices. The additional evaluation code is included, but real-data results have not been regenerated.

## License

See `LICENSE`. Confirm the right to publish the code and results with all contributors; dataset access is governed separately.
