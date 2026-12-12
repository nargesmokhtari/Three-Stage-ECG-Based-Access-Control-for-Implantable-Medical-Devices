# Three-Stage ECG-Based Access Control for Implantable Medical Devices

Research implementation of a three-stage ECG-based authentication framework for identity verification, replay detection, and learned proximity verification. The system uses a depthwise-separable 1D CNN, stage-specific pooling, triplet loss, FFT-derived proximity features, and joint multi-task fine-tuning.

## Repository structure

```text
notebooks/ECG_IMD.ipynb
script/run_experiments.py
reference_results/
requirements.txt
```

## Running the experiments

1. Open `notebooks/ECG_IMD.ipynb` in Kaggle and enable a GPU. Enable Internet if `ishneholterlib` needs to be installed.
2. Attach the authorized E-HOL-03-0202-003 (IDEAL) Holter dataset and set `DATASET_ROOTS` if necessary. The current root is `/kaggle/input/datasets/nmokhtay`.
3. Run all cells in order. Alternatively, install the dependencies with `pip install -r requirements.txt`, adjust `DATASET_ROOTS` and `OUTPUT_ROOT`, and run `python script/run_experiments.py`.
4. Metrics, plots, and checkpoints are generated in `OUTPUT_ROOT`. The included dependency list is not a frozen environment lockfile.

The recorded experiment uses 199 subjects (139 train, 29 validation, 31 test), 200 Hz ECG, 400-sample windows, and seed 42. GPU determinism was disabled. The notebook and script share the same executable source. Initialization and smoke tests preceding training are retained to preserve the original random-number consumption.

## Experiments

- Independent and joint training of the three authentication stages.
- Identity verification and identification, replay detection, and proximity verification.
- Replay lag baseline, ACIMD per-attack comparison, and hybrid proximity decision.
- Pooled ACIMD versus hybrid-score AUC comparison.
- Cascade and majority voting, including validation-calibrated conditional estimates.
- ROC curves, confusion matrices, parameter counts, and GPU latency.

## Recorded results

These are aggregate results from a single execution of the full experimental workflow, not a new execution of this repository or a claim of exact manuscript reproduction.

The joint model achieved identity AUC 0.9957 and EER 3.24%, replay accuracy 92.53% (AUC 0.9855), and proximity accuracy 94.35% (AUC 0.9960). With binary thresholds calibrated on validation, test accuracy was 92.82% for replay and 96.58% for proximity. 

In the separate experiment with the independent proximity head, the CNN rejected 99.84% of amplitude-matched forgeries, versus 0% for ACIMD. The pooled hybrid-score AUC was 0.9967 versus 0.9628 for ACIMD. The replay lag baseline reached 64.00% accuracy. The complete shared model contains 458,018 unique parameters, including the identity projector and FFT-augmented head.


## Data availability

The ECG recordings, participant identifiers, trained checkpoints, and unpublished manuscript are not distributed. Obtain the dataset from the authorized provider and follow its access and use conditions. Included results are aggregate statistics and plots only.

## License

See [LICENSE](LICENSE).
