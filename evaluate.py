"""Evaluate a frozen, fully trained plan on test, using saved validation thresholds."""
from pathlib import Path
import argparse
from nodule_cnn.experiments import evaluate_plan
from nodule_cnn.logging_utils import select_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("outputs/final_plan.json"))
    parser.add_argument("--data-root", type=Path, default=Path("nodule_data"))
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--final-test", action="store_true",
                        help="Explicitly expose test scores after finalizing all model choices")
    args = parser.parse_args()
    if not args.final_test:
        parser.error("Pass --final-test only after finalizing configurations and training every frozen run")
    summary, aggregate = evaluate_plan(args.plan, args.data_root, select_device(args.device))
    print(summary.to_string(index=False))
    print(aggregate.to_string())


if __name__ == "__main__":
    main()
