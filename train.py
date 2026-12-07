"""Run configured experiments from the VS Code terminal. Test data stays unused."""
from pathlib import Path
import argparse

from nodule_cnn.config import load_plan
from nodule_cnn.data import load_raw_splits
from nodule_cnn.engine import run_experiment, summarize_validation
from nodule_cnn.experiments import freeze_plan
from nodule_cnn.logging_utils import select_device, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.json"))
    parser.add_argument("--data-root", type=Path, default=Path("nodule_data"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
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
