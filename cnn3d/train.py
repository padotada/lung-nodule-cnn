"""Run configured experiments from the VS Code terminal. Test data stays unused."""
from pathlib import Path
import argparse

from cnn3d_core.config import load_plan
from cnn3d_core.data import load_raw_splits
from cnn3d_core.engine import run_experiment, summarize_validation
from cnn3d_core.experiments import freeze_plan
from cnn3d_core.logging_utils import select_device, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("cnn3d/configs/comparison.json"))
    parser.add_argument("--data-root", type=Path, default=Path("nodule_data"))
    parser.add_argument("--output-root", type=Path, default=Path("cnn3d/outputs"))
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--cpu-threads", type=int, default=None)
    args = parser.parse_args()
    if args.cpu_threads is not None:
        import torch
        if args.cpu_threads < 1:
            parser.error("--cpu-threads must be positive")
        torch.set_num_threads(args.cpu_threads)
    stage, configs = load_plan(args.config)
    device = select_device(args.device)
    print("Device:", device)
    raw, manifest = load_raw_splits(args.data_root)
    labels = raw["train"][1].reshape(-1)
    expected_weight = float((labels == 0).sum() / (labels == 1).sum())
    if any(abs(c.positive_weight - expected_weight) > 1e-12 for c in configs):
        raise ValueError("positive_weight must equal the training-only negative/positive ratio")
    if stage == "final":
        print("Frozen final plan:", freeze_plan(configs, manifest, args.output_root))
    paths = []
    for config in configs:
        paths.append(run_experiment(config, raw, manifest, args.output_root, device, stage=stage))
        # Update the overview after every completed run, so interruption preserves progress.
        summarize_validation(paths, args.output_root / f"{stage}_validation_summary.csv")
    write_json(args.output_root / f"{stage}_latest_runs.json",
               {"runs": [str(path.resolve()) for path in paths]})
    print("Results:", args.output_root.resolve())


if __name__ == "__main__":
    main()
