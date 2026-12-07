"""Plot five analyses from saved final-run histories and predictions."""
import argparse
from pathlib import Path

from analysis_tools.reporting import generate_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("outputs/final_plan.json"))
    parser.add_argument("--data-root", type=Path, default=Path("nodule_data"))
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--split", choices=["val", "test"], default="test",
                        help="Only reads predictions that have already been saved")
    parser.add_argument("--examples-per-category", type=int, choices=range(1, 6), default=2)
    args = parser.parse_args()
    try:
        output, metrics, _ = generate_report(args.plan, args.data_root, args.output_root,
                                            args.split, args.examples_per_category)
    except (ValueError, FileNotFoundError, KeyError) as error:
        parser.exit(1, f"Analysis error: {error}\n")
    print(f"Generated all five analyses for {len(metrics)} saved runs ({args.split}).")
    print(metrics[["model", "seed", "epochs_completed", "best_epoch", "roc_auc", "f1"]]
          .to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nPlots, CSV tables, and example sheets:", output)
    print("Open analysis_walkthrough.ipynb to inspect them step by step.")


if __name__ == "__main__":
    main()
