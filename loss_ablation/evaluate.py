"""Evaluate a frozen, fully trained plan on test, using saved validation thresholds."""
from pathlib import Path
import argparse
import pandas as pd
from ablation_core.experiments import evaluate_plan
from ablation_core.logging_utils import select_device


def print_results(summary, aggregate, output_root):
    """Keep console tables narrow; complete evaluation fields remain in CSV."""
    metrics = {
        "roc_auc": "ROC-AUC", "ap": "AP", "accuracy": "Acc",
        "precision": "Prec", "recall": "Recall", "specificity": "Spec",
        "f1": "F1", "threshold": "Thr",
    }
    columns = {"seed": "Seed", **{
        f"test_selected_{key}": label for key, label in metrics.items()
    }}
    print("\nTest results (threshold selected on validation)")
    for model, runs in summary.groupby("model", sort=True):
        print(f"\n{model}")
        table = runs.sort_values("seed")[list(columns)].rename(columns=columns)
        print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    print("\nAcross seeds: mean +/- sample standard deviation")
    labels = {
        **{f"test_selected_{key}": label for key, label in metrics.items()
           if key != "threshold"},
        "test_0_5_f1": "F1 @ 0.5",
        "trainable_parameters": "Parameters",
        "mean_epoch_seconds": "Epoch seconds",
    }
    # Put metrics in rows so adding metrics does not widen the terminal output.
    for model, row in aggregate.sort_index().iterrows():
        count = int((summary["model"] == model).sum())
        values = []
        for key, label in labels.items():
            mean, std = row[f"{key}_mean"], row[f"{key}_std"]
            mean_text = f"{mean:.0f}" if key == "trainable_parameters" else f"{mean:.4f}"
            std_text = "n/a" if pd.isna(std) else (
                f"{std:.0f}" if key == "trainable_parameters" else f"{std:.4f}")
            values.append({"Metric": label, "Mean +/- SD": f"{mean_text} +/- {std_text}"})
        print(f"\n{model} (n={count})")
        print(pd.DataFrame(values).to_string(index=False))
    print("\nAP = average precision; Thr = validation-selected threshold.")
    print("Epoch seconds measures training + validation compute.")
    print("\nComplete results:")
    print(" ", Path(output_root) / "test_summary.csv")
    print(" ", Path(output_root) / "test_aggregate.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("loss_ablation/outputs/final_plan.json"))
    parser.add_argument("--data-root", type=Path, default=Path("nodule_data"))
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--final-test", action="store_true",
                        help="Explicitly expose test scores after finalizing all model choices")
    args = parser.parse_args()
    if not args.final_test:
        parser.error("Pass --final-test only after finalizing configurations and training every frozen run")
    summary, aggregate = evaluate_plan(args.plan, args.data_root, select_device(args.device))
    print_results(summary, aggregate, args.plan.parent)


if __name__ == "__main__":
    main()
