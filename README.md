# Three-Stage ECG-Based Access Control for Implantable Medical Devices

A research prototype for ECG-based identity verification, replay detection, and proximity verification in implantable medical device (IMD) access control. The method uses a lightweight depthwise-separable 1D convolutional backbone and task-specific heads with invariance scheduling.

## Implementation status

This branch contains a **revised primary-experiment notebook**. It is a proposed implementation of the subject-disjoint training and evaluation protocol, not the original execution that produced the manuscript results. The revised notebook has not yet been retrained on the real ECG dataset. The existing modular code in `src/` and `script/` is retained as a legacy experimental implementation and is not synchronized with the revised notebook. Use the notebook for the revised protocol; the legacy scripts are not a verified reproduction entry point.

## Method

| Stage | Objective | Representation | Training objective |
|---|---|---|---|
| 1 | Identity verification | Global average pooling and a 64-dimensional normalized embedding | Triplet loss |
| 2 | Replay detection | Temporal feature sequence without global average pooling | Binary cross-entropy |
| 3 | ECG-based proximity verification | Temporal features and FFT-derived lag/correlation features in the revised notebook | Binary cross-entropy |

The backbone takes a two-lead ECG window of shape `2 × 400` and produces a `256 × 25` temporal feature map. The stages are designed for serial access-control decisions: all three checks must pass. The revised notebook evaluates the primary stage-level tasks; it does not reproduce every cascade, robustness, or baseline experiment in the manuscript.

## Dataset and evaluation protocol

The project uses the E-HOL-03-0202-003 Holter ECG database (THEW/IDEAL), sampled at 200 Hz. Raw recordings are not included. Obtain access to the dataset under its applicable data-use terms.

The revised protocol targets 199 usable subjects, with a subject-level split of 139 training, 29 validation, and 31 test subjects. All windows from a subject remain within the same partition. The validation partition is used for checkpoint selection and threshold calibration; the held-out test partition is used for final evaluation. The notebook verifies the partition sizes and disjointness. Earlier experiments used a two-way 80/20 split.

## Repository structure

```text
.
├── README.md
├── notebooks/
│   └── ECG_IMD_corrected_primary.ipynb  # revised primary experiment
├── src/                                # legacy modular implementation
├── script/                             # legacy experiment entry points
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Running the revised notebook

1. Install the dependencies in `requirements.txt` in a Python environment with Jupyter, or open the notebook in Kaggle with a compatible PyTorch environment. A CUDA GPU is recommended.
2. Obtain authorized access to the ECG dataset and configure `ECG_DATA_ROOT` to point to the directory containing the `.ecg` recordings. Alternatively, edit `DATASET_ROOTS` in the configuration cell.
3. Set a fresh `ECG_OUTPUT_ROOT` for the experiment to avoid mixing outputs with prior runs.
4. Execute the notebook sequentially. The first code cell installs additional dependencies if necessary.
5. Keep subject identifiers, raw ECG data, and model checkpoints private unless their release is expressly permitted.

The notebook writes `subject_split.json`, `validation_thresholds.json`, and `test_metrics.json` under the configured output directory's `results/` subdirectory.

## Experimental results

**Revised protocol: pending real-data execution.** No accuracy, AUC, EER, or attack-detection results are claimed for this revision. Manuscript-reported metrics and legacy experiment outputs must be distinguished from newly reproduced results. Add aggregate test metrics here only after completing and documenting the revised experiment.

## Limitations

This is a research simulation. ECG-based proximity verification is evaluated under a modeled inter-lead relationship, not a physical RF distance bound. Clinical deployment, hardware ranging, and real-device security validation have not been established by this notebook. It is not intended for controlling actual medical devices.

## License

See `LICENSE` for the repository's existing license. Access to the ECG dataset is governed separately by its data-use terms.
