"""Train all nine prespecified loss-swap experiments; no test inference here."""
from pathlib import Path
import argparse
import math
import torch

from ablation_core.config import ExperimentConfig
from ablation_core.data import file_sha256, load_raw_splits
from ablation_core.engine import run_experiment, summarize_validation
from ablation_core.experiments import freeze_plan
from ablation_core.logging_utils import read_json, select_device, write_json


def load_study(path):
    study = read_json(path)
    if study["stage"] != "final":
        raise ValueError("This follow-up study must be frozen before training")
    runs = []
    for group in study["groups"]:
        for seed in group["seeds"]:
            runs.append((ExperimentConfig(model=group["model"], seed=seed, **group["training"]), group["cpu_threads"]))
    identities = [(config.model, config.seed) for config, _ in runs]
    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate model/seed")
    return study, runs


def verify_loss_policies(runs, training_labels):
    labels = training_labels.reshape(-1)
    positives, negatives = int((labels == 1).sum()), int((labels == 0).sum())
    if min(positives, negatives) == 0:
        raise ValueError("Both training classes are required")
    weight = negatives / positives
    for config, threads in runs:
        expected = 1.0 if config.model == "cnn3d" else weight
        if not math.isclose(config.positive_weight, expected, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Expected weighted 2D and unweighted 3D, using training labels only")
        if type(threads) is not int or threads < 1:
            raise ValueError("Invalid CPU thread setting")
    return weight


def verify_baseline_settings(study, runs):
    baselines = {}
    for plan_path in study["baseline_plans"]:
        for entry in read_json(plan_path)["entries"]:
            cfg = dict(entry["spec"]["config"])
            cfg.pop("positive_weight", None)
            baselines[(cfg["model"], cfg["seed"])] = cfg
    for config, _ in runs:
        actual = config.to_dict()
        actual.pop("positive_weight")
        if actual != baselines[(config.model, config.seed)]:
            raise ValueError("A setting other than positive_weight differs from the prior run")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("loss_ablation/study.json"))
    parser.add_argument("--data-root", type=Path, default=Path("nodule_data"))
    parser.add_argument("--output-root", type=Path, default=Path("loss_ablation/outputs"))
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()
    study, runs = load_study(args.study)
    verify_baseline_settings(study, runs)
    raw, manifest = load_raw_splits(args.data_root)
    weight = verify_loss_policies(runs, raw["train"][1])
    provenance = {"study": study, "study_sha256": file_sha256(args.study),
                  "runner_sha256": file_sha256(__file__), "archive_sha256": manifest["archive_sha256"],
                  "training_positive_weight": weight,
                  "baseline_plan_hashes": {p: file_sha256(p) for p in study["baseline_plans"]}}
    path = args.output_root / "study_manifest.json"
    if path.exists() and read_json(path) != provenance:
        raise RuntimeError("Study/provenance changed; choose a new output root")
    write_json(path, provenance)
    device = select_device(args.device)
    print("Device:", device, "| Training-only positive weight:", weight, flush=True)
    print("Frozen final plan:", freeze_plan([c for c, _ in runs], manifest, args.output_root), flush=True)
    paths = []
    for config, threads in runs:
        torch.set_num_threads(threads)
        print(f"Starting {config.model} seed={config.seed}, positive_weight={config.positive_weight}, CPU threads={threads}", flush=True)
        paths.append(run_experiment(config, raw, manifest, args.output_root, device, stage="final"))
        summarize_validation(paths, args.output_root / "final_validation_summary.csv")
    write_json(args.output_root / "final_latest_runs.json", {"runs": [str(p.resolve()) for p in paths]})
    print("Completed all", len(paths), "training/validation runs:", args.output_root.resolve())


if __name__ == "__main__":
    main()
