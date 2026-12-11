import argparse
import os


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the ECG-IMD model.")
    parser.add_argument("--data-root", required=True, help="Authorized local ECG recording directory")
    parser.add_argument("--output-root", required=True, help="New or empty private experiment directory")
    parser.add_argument("--primary-only", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--example-signals", action="store_true", help="Save private example ECG plots")
    args = parser.parse_args()
    os.environ["ECG_DATA_ROOT"] = args.data_root
    os.environ["ECG_OUTPUT_ROOT"] = args.output_root
    from src.pipeline import run_experiment
    run_experiment(extended=not args.primary_only, plots=not args.no_plots, example_signals=args.example_signals)


if __name__ == "__main__":
    main()
