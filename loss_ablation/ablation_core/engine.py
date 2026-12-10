"""Training and validation. No test dataset is accessed by this module."""
from pathlib import Path
import math
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from .config import ExperimentConfig
from .data import make_loaders
from .logging_utils import (capture_rng, configure_reproducibility, digest_json, environment_info,
                            read_json, restore_rng, save_checkpoint, source_hash, sync_device,
                            utc_now, write_csv, write_json)
from .metrics import choose_threshold, compute_metrics
from .models import build_model, parameter_count


def run_spec(config, archive_sha256, stage):
    if stage not in ("pilot", "final"):
        raise ValueError("stage must be pilot or final")
    return {"config": config.to_dict(), "stage": stage, "archive_sha256": archive_sha256,
            "source_sha256": source_hash()}


def run_directory(output_root, spec):
    cfg = spec["config"]
    return Path(output_root) / spec["stage"] / f"{cfg['model']}_seed{cfg['seed']}_{digest_json(spec)[:16]}"


def train_one_epoch(model, loader, optimizer, device, positive_weight=1.0):
    model.train()
    loss_sum, count = 0.0, 0
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        # Both tensors have shape (B,); sigmoid is inside this stable loss.
        loss = nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=torch.tensor(positive_weight, device=device))
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError("Nonfinite gradient")
        optimizer.step()
        loss_sum += loss.item() * len(y)
        count += len(y)
    if count == 0:
        raise ValueError("Empty training loader")
    return loss_sum / count


@torch.no_grad()
def predict_probabilities(model, loader, device, positive_weight=1.0):
    model.eval()
    rows, loss_sum = [], 0.0
    for x, y, indices in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=torch.tensor(positive_weight, device=device), reduction="sum").item()
        probabilities = logits.sigmoid().cpu().tolist()
        rows.extend(zip(indices.tolist(), y.cpu().tolist(), probabilities))
    if not rows:
        raise ValueError("Empty evaluation loader")
    frame = pd.DataFrame(rows, columns=["split_index", "label", "probability"])
    frame["label"] = frame["label"].astype(int)
    return frame, loss_sum / len(frame)


def load_best(run_path, device):
    checkpoint = torch.load(Path(run_path) / "best_checkpoint.pt", map_location="cpu", weights_only=True)
    cfg = ExperimentConfig(**checkpoint["spec"]["config"])
    model = build_model(cfg.model, cfg.dropout).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def run_experiment(config, raw_splits, data_manifest, output_root, device, stage="pilot"):
    """Train/resume a configuration, restore best validation weights, log validation results."""
    spec = run_spec(config, data_manifest["archive_sha256"], stage)
    path = run_directory(output_root, spec)
    path.mkdir(parents=True, exist_ok=True)
    if (path / "config.json").exists() and read_json(path / "config.json") != spec:
        raise RuntimeError("Existing run identity differs")
    write_json(path / "config.json", spec)
    if (path / "training_complete.json").exists():
        print("Skipping completed:", path.name)
        return path
    write_json(path / "data_manifest.json", data_manifest)
    configure_reproducibility(config.seed)
    model = build_model(config.model, config.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    loaders, generator = make_loaders(raw_splits, config, device)
    env = environment_info(device)
    history, segments = [], []
    best_auc, best_loss, best_epoch, best_state = -math.inf, math.inf, 0, None
    bad_epochs, start_epoch, elapsed, seconds_to_best = 0, 1, 0.0, 0.0

    if (path / "last_checkpoint.pt").exists():
        state = torch.load(path / "last_checkpoint.pt", map_location="cpu", weights_only=True)
        if state["spec"] != spec:
            raise RuntimeError("Resume configuration, code or data mismatch")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        for parameters in optimizer.state.values():
            for key, value in parameters.items():
                if isinstance(value, torch.Tensor):
                    parameters[key] = value.to(device)
        history, segments = state["history"], state["environments"]
        best_auc, best_loss = state["best_auc"], state["best_loss"]
        best_epoch, best_state = state["best_epoch"], state["best_state"]
        bad_epochs, start_epoch = state["bad_epochs"], state["epoch"] + 1
        elapsed, seconds_to_best = state["elapsed"], state["seconds_to_best"]
        restore_rng(state["rng"], generator)
        if segments[-1]["environment"] != env:
            print("Environment changed: resumed trajectory is approximate; see environment.json")
        print(f"Resuming {path.name} at epoch {start_epoch}")
    segments.append({"started_at": utc_now(), "environment": env})
    write_json(path / "environment.json", {"segments": segments,
        "resume": "Last complete epoch with all RNG states; CUDA MaxPool3d backward may be nondeterministic, so GPU continuation is approximate."})

    for epoch in range(start_epoch, config.max_epochs + 1):
        if bad_epochs >= config.patience:
            break
        sync_device(device)
        start = time.perf_counter()
        train_loss = train_one_epoch(model, loaders["train"], optimizer, device, config.positive_weight)
        validation, val_loss = predict_probabilities(model, loaders["val"], device, config.positive_weight)
        metrics = compute_metrics(validation.label, validation.probability, 0.5)
        if metrics["roc_auc"] is None:
            raise ValueError("Validation must contain both classes for checkpoint ROC-AUC")
        sync_device(device)
        epoch_seconds = time.perf_counter() - start
        elapsed += epoch_seconds
        auc = metrics["roc_auc"]
        improved = auc > best_auc or (auc == best_auc and val_loss < best_loss)
        if improved:
            best_auc, best_loss, best_epoch, bad_epochs = auc, val_loss, epoch, 0
            seconds_to_best = elapsed
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            bad_epochs += 1
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        **{"val_" + key: value for key, value in metrics.items()},
                        "epoch_seconds": epoch_seconds})
        # One authoritative snapshot also includes best_state: interruption between
        # separate best/last file writes cannot corrupt checkpoint selection.
        snapshot = {"spec": spec, "epoch": epoch, "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(), "history": history,
                    "best_auc": best_auc, "best_loss": best_loss, "best_epoch": best_epoch,
                    "best_state": best_state, "bad_epochs": bad_epochs, "elapsed": elapsed,
                    "seconds_to_best": seconds_to_best, "rng": capture_rng(generator),
                    "environments": segments}
        save_checkpoint(path / "last_checkpoint.pt", snapshot)
        if improved:
            save_checkpoint(path / "best_checkpoint.pt", {"spec": spec, "model_state": best_state,
                "best_epoch": best_epoch, "validation_auc": best_auc, "validation_loss": best_loss})
        write_csv(path / "history.csv", pd.DataFrame(history))
        print(f"{config.model} seed={config.seed} epoch={epoch:02d} "
              f"train_loss={train_loss:.4f} val_auc={auc:.4f} seconds={epoch_seconds:.2f}")

    # Always reconstruct best from the authoritative snapshot, even after interruption.
    save_checkpoint(path / "best_checkpoint.pt", {"spec": spec, "model_state": best_state,
        "best_epoch": best_epoch, "validation_auc": best_auc, "validation_loss": best_loss})
    model.load_state_dict(best_state)
    validation, _ = predict_probabilities(model, loaders["val"], device, config.positive_weight)
    threshold = choose_threshold(validation.label, validation.probability)
    selected = compute_metrics(validation.label, validation.probability, threshold["threshold"])
    fixed = compute_metrics(validation.label, validation.probability, 0.5)
    write_csv(path / "validation_predictions.csv", validation)
    write_csv(path / "history.csv", pd.DataFrame(history))
    write_json(path / "threshold.json", threshold)
    summary = {"model": config.model, "seed": config.seed, "stage": stage,
               "best_epoch": best_epoch, "epochs_completed": len(history),
               "trainable_parameters": parameter_count(model), "train_validation_seconds": elapsed,
               "seconds_to_best": seconds_to_best,
               "mean_epoch_seconds": float(np.mean([r["epoch_seconds"] for r in history])),
               "timing_scope": "Train+validation compute; excludes checkpoint/file I/O and startup.",
               "validation_selected": selected, "validation_0_5": fixed}
    plot_history(path)
    write_json(path / "training_complete.json", summary)
    return path


def plot_history(path):
    import matplotlib.pyplot as plt
    frame = pd.read_csv(Path(path) / "history.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    axes[0].plot(frame.epoch, frame.train_loss, label="train")
    axes[0].plot(frame.epoch, frame.val_loss, label="validation")
    axes[0].set(xlabel="Epoch", ylabel="BCE loss (configured weighting)")
    axes[0].legend()
    axes[1].plot(frame.epoch, frame.val_roc_auc)
    axes[1].set(xlabel="Epoch", ylabel="Validation ROC-AUC", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(Path(path) / "learning_curves.png", dpi=150)
    plt.close(fig)


def summarize_validation(paths, output_path):
    rows = []
    for path in paths:
        result = read_json(Path(path) / "training_complete.json")
        row = {key: value for key, value in result.items() if not isinstance(value, dict)}
        row["run_path"] = str(Path(path).resolve())
        for policy in ("validation_selected", "validation_0_5"):
            row.update({policy + "_" + key: value for key, value in result[policy].items()})
        rows.append(row)
    frame = pd.DataFrame(rows).sort_values(["model", "seed"])
    write_csv(output_path, frame)
    return frame
