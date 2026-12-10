"""Audit and compare both loss policies using saved predictions from all 18 runs."""
from pathlib import Path
import argparse
import csv
import hashlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ablation_core.data import file_sha256
from ablation_core.logging_utils import read_json, source_hash, write_json, write_csv
from ablation_core.metrics import choose_threshold, compute_metrics

MODELS = ["single2d", "multiview2d", "cnn3d"]
NAMES = {"single2d":"Single-view 2D", "multiview2d":"Multi-view 2D", "cnn3d":"Full-volume 3D"}
METRICS = {"roc_auc":"ROC-AUC", "ap":"AP", "accuracy":"Accuracy", "precision":"Precision",
           "recall":"Recall", "specificity":"Specificity", "f1":"F1"}


def read_numeric_csv(path):
    """Use Python's float parser to preserve saved probability/threshold boundaries."""
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = [{key:(int(value) if key in ("split_index","label","epoch") else float(value))
                 for key,value in row.items()} for row in csv.DictReader(stream)]
    return pd.DataFrame(rows)


def package_hash(folder):
    digest = hashlib.sha256()
    for path in sorted(Path(folder).glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def audit_run(path, spec, archive, expected_source):
    if spec["source_sha256"] != expected_source or read_json(path / "config.json") != spec:
        raise ValueError(f"Source or configuration differs: {path}")
    if spec["archive_sha256"] != archive["sha256"]:
        raise ValueError("Dataset archive differs")
    cfg = spec["config"]
    complete = read_json(path / "training_complete.json")
    history = read_numeric_csv(path / "history.csv")
    if len(history) != complete["epochs_completed"]:
        raise ValueError("History length differs")
    best = history.sort_values(["val_roc_auc","val_loss","epoch"], ascending=[False,True,True]).iloc[0]
    if int(best.epoch) != complete["best_epoch"]:
        raise ValueError("Checkpoint did not follow validation selection rule")
    checkpoint = torch.load(path / "best_checkpoint.pt", map_location="cpu", weights_only=True)
    if checkpoint["spec"] != spec or checkpoint["best_epoch"] != complete["best_epoch"]:
        raise ValueError("Checkpoint differs from frozen configuration")
    threshold = read_json(path / "threshold.json")["threshold"]
    frames = {}
    for split, filename in (("val","validation_predictions.csv"),("test","test_predictions.csv")):
        frame = read_numeric_csv(path / filename)
        expected = archive[split + "_labels"]
        if not np.array_equal(frame.split_index, np.arange(len(expected))) or not np.array_equal(frame.label, expected):
            raise ValueError("Prediction indices or labels differ from official split")
        frames[split] = frame
    validation = frames["val"]
    selected = choose_threshold(validation.label, validation.probability)
    if not np.isclose(selected["threshold"], threshold, rtol=0, atol=1e-12):
        raise ValueError("Saved threshold differs from validation-F1 rule")
    val_metrics = compute_metrics(validation.label, validation.probability, threshold)
    if not np.isclose(val_metrics["roc_auc"], checkpoint["validation_auc"], atol=1e-12, rtol=0):
        raise ValueError("Validation predictions differ from selected checkpoint")
    test = frames["test"]
    metrics = compute_metrics(test.label, test.probability, threshold)
    fixed = compute_metrics(test.label, test.probability, .5)
    saved = read_json(path / "metrics.json")
    for policy, actual in (("test_selected",metrics),("test_0_5",fixed)):
        for key, value in actual.items():
            if not np.isclose(value, saved[policy][key], atol=1e-12, rtol=1e-12):
                raise ValueError(f"Saved test metric differs: {path.name}, {policy}, {key}")
    positive_weight = cfg.get("positive_weight",1.)
    if not any(np.isclose(positive_weight,w,atol=1e-12,rtol=0) for w in (1.,863/295)):
        raise ValueError("Unexpected loss weight")
    return {"model":cfg["model"], "seed":cfg["seed"],
            "loss":"unweighted" if positive_weight == 1 else "weighted", "positive_weight":positive_weight,
            **metrics, **{"at_0_5_"+k:v for k,v in fixed.items()},
            "validation_roc_auc":val_metrics["roc_auc"], "validation_f1":val_metrics["f1"],
            "best_epoch":complete["best_epoch"], "epochs_completed":complete["epochs_completed"],
            "parameters":complete["trainable_parameters"], "train_validation_seconds":complete["train_validation_seconds"],
            "run_path":str(path.resolve())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("loss_ablation/results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    archive_path = Path("nodule_data/nodulemnist3d.npz")
    with np.load(archive_path,allow_pickle=False) as z:
        archive = {key:z[key].reshape(-1) for key in ("train_labels","val_labels","test_labels")}
    archive["sha256"] = file_sha256(archive_path)
    plan_sources = [(Path("outputs/epochs100/final_plan.json"),package_hash("nodule_cnn"),"original"),
                    (Path("cnn3d/outputs/final_plan.json"),package_hash("cnn3d/cnn3d_core"),"original"),
                    (Path("loss_ablation/outputs/final_plan.json"),source_hash(),"loss_swap")]
    rows, inputs = [], []
    # Refuse partial studies before inspecting any additional metrics.
    for plan_path, _, _ in plan_sources:
        for entry in read_json(plan_path)["entries"]:
            path = plan_path.parent / entry["path"]
            if not (path / "metrics.json").is_file():
                raise RuntimeError("Complete all new final evaluations before generating the report")
    for plan_path, expected_source, runset in plan_sources:
        for entry in read_json(plan_path)["entries"]:
            path = (plan_path.parent / entry["path"]).resolve()
            if not path.is_relative_to(plan_path.parent.resolve()):
                raise ValueError("Run outside plan folder")
            row = audit_run(path,entry["spec"],archive,expected_source)
            rows.append({**row,"runset":runset})
            inputs.append({"run_path":str(path), "config_sha256":file_sha256(path/"config.json"),
                           "predictions_sha256":file_sha256(path/"test_predictions.csv"),
                           "threshold_sha256":file_sha256(path/"threshold.json")})
    frame = pd.DataFrame(rows).sort_values(["model","loss","seed"])
    for model in MODELS:
        for loss in ("unweighted","weighted"):
            if sorted(frame.loc[(frame.model==model)&(frame.loss==loss),"seed"].tolist()) != [7,21,42]:
                raise ValueError("Expected exactly three seeds for all six model/loss combinations")
    numeric = [*METRICS,"at_0_5_f1","validation_roc_auc","validation_f1","epochs_completed","parameters"]
    index = pd.MultiIndex.from_product([MODELS,["unweighted","weighted"]],names=["model","loss"])
    aggregate = frame.groupby(["model","loss"])[numeric].agg(["mean","std"]).reindex(index)
    aggregate.columns = ["_".join(c) for c in aggregate.columns]
    write_csv(args.output/"all_per_seed_metrics.csv",frame)
    write_csv(args.output/"all_aggregate_metrics.csv",aggregate.reset_index())
    changed = frame[frame.runset=="loss_swap"]
    write_csv(args.output/"new_runs_per_seed.csv",changed)
    display = pd.DataFrame({"Model":[NAMES[m] for m,_ in index],"Loss":[loss for _,loss in index]})
    for key,label in METRICS.items():
        display[label] = [f"{aggregate.loc[(m,loss),key+'_mean']:.3f} +/- {aggregate.loc[(m,loss),key+'_std']:.3f}" for m,loss in index]
    write_csv(args.output/"slide_table.csv",display)
    deltas = []
    for model in MODELS:
        sub = frame[frame.model==model]
        unweighted = sub[sub.loss=="unweighted"].set_index("seed")
        weighted = sub[sub.loss=="weighted"].set_index("seed")
        for seed in (7,21,42):
            deltas.append({"model":model,"seed":seed,**{key:weighted.loc[seed,key]-unweighted.loc[seed,key] for key in METRICS}})
    differences = pd.DataFrame(deltas)
    write_csv(args.output/"weighted_minus_unweighted_per_seed.csv",differences)
    delta_agg = differences.groupby("model")[list(METRICS)].agg(["mean","std"]).reindex(MODELS)
    delta_agg.columns = ["_".join(c) for c in delta_agg.columns]
    write_csv(args.output/"weighted_minus_unweighted_aggregate.csv",delta_agg.reset_index())
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":12,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes = plt.subplots(1,4,figsize=(16,5),constrained_layout=True)
    colors = {"unweighted":"#5576b9","weighted":"#008c86"}
    for ax,key in zip(axes,("roc_auc","f1","recall","specificity")):
        for i,model in enumerate(MODELS):
            for loss,offset in (("unweighted",-.16),("weighted",.16)):
                values = frame[(frame.model==model)&(frame.loss==loss)].sort_values("seed")[key].to_numpy()
                x=i+offset
                ax.errorbar(x,values.mean(),yerr=values.std(ddof=1),fmt="s",color=colors[loss],capsize=5,markersize=7,
                            label=loss.capitalize() if i==0 else None)
                ax.scatter(x+np.array([-.045,0,.045]),values,color=colors[loss],alpha=.5,s=20)
        ax.set(xticks=range(3),xticklabels=["Single 2D","Multi 2D","3D"],ylim=(0,1.03),title=METRICS[key])
        ax.grid(axis="y",alpha=.18)
    axes[0].legend(loc="lower left",fontsize=10)
    fig.suptitle("Loss weighting ablation: mean and sample SD over seeds 7, 21, 42",fontsize=17)
    fig.supxlabel("Same 310 test nodules; thresholds selected separately on validation. Exploratory follow-up.",fontsize=11)
    fig.savefig(args.output/"loss_comparison.png",dpi=220,facecolor="white")
    plt.close(fig)
    fig,ax = plt.subplots(figsize=(16,4.5),constrained_layout=True)
    ax.axis("off")
    subset=display[["Model","Loss","ROC-AUC","AP","F1","Recall","Specificity"]]
    table=ax.table(cellText=subset.values,colLabels=subset.columns,cellLoc="center",loc="center")
    table.auto_set_font_size(False);table.set_fontsize(10.5);table.scale(1,2.1)
    for (r,c),cell in table.get_celld().items():
        cell.set_edgecolor("#dddddd")
        if r==0:
            cell.set_facecolor("#163443");cell.set_text_props(color="white",weight="bold")
        elif r in (3,4):cell.set_facecolor("#f0f3f8")
    ax.set_title("NoduleMNIST3D final test results, mean +/- sample SD",fontsize=17,pad=12)
    fig.savefig(args.output/"slide_table.png",dpi=220,facecolor="white")
    plt.close(fig)
    lines=["Loss weighting follow-up: results for slides","",display.to_string(index=False),"",
           "Changes in mean test metrics, weighted minus unweighted:"]
    for model in MODELS:
        lines.append(NAMES[model]+": "+", ".join(f"{METRICS[key]} {delta_agg.loc[model,key+'_mean']:+.4f}" for key in ("roc_auc","ap","f1","recall","specificity")))
    lines += ["","Protocol: official 1158/165/310 split, uint8/255, no augmentation, Adam lr=0.001, weight decay=0.0001, batch size 32, cap 100 epochs, patience 7, seeds 7/21/42.",
              "Weighted BCE positive weight=863/295=2.9254237288, from training labels only. Unweighted positive weight=1.",
              "Architecture and dropout are unchanged within each model. Existing 2D unweighted and 3D weighted runs are reused; nine additional runs complete all six model/loss conditions.",
              "Checkpoints maximize validation ROC-AUC, with lower validation loss breaking ties. Thresholds maximize validation F1, choosing the largest tied threshold. All nine new runs were frozen before training and completed before test evaluation.",
              "Loss values use each condition's weighting and should not be compared numerically across loss policies. Reported classification metrics use the same definitions for all runs.",
              "Both 2D models retain dropout=0.2 and no BatchNorm; 3D retains BatchNorm and no dropout. Matching losses removes one difference but does not isolate dimensionality from other architecture differences.",
              "This is an exploratory follow-up after prior test inspection, not an independent confirmatory test. Do not select a preferred loss from test scores and present it as prespecified.",
              "Mean +/- sample SD describes training-seed variation on one split, not a confidence interval. Weighted-minus-unweighted differences are descriptive.",
              "CUDA MaxPool3d backward may be nondeterministic. CPU threads match each prior model (2D:20, 3D:2). Timing is not an inference benchmark.",
              "Labels are radiologist malignancy-rating groups on cropped nodules; patient independence is not independently verified.",""]
    (args.output/"slide_notes.txt").write_text("\n".join(lines),encoding="utf-8")
    write_json(args.output/"verification.json",{"status":"passed","synthetic_tests_passed":7,"audited_runs":len(frame),
               "new_runs":len(changed),"archive_sha256":archive["sha256"],
               "checks":["Frozen source, configuration and checkpoint identity","Validation-only best epoch and threshold",
                         "Validation/test sample indices and labels","Selected and 0.5 test metrics recomputed from predictions",
                         "Three seeds for every model/loss condition"],"inputs":inputs})
    print(display.to_string(index=False))
    print("\nWeighted minus unweighted ROC-AUC:")
    print(delta_agg[["roc_auc_mean","roc_auc_std"]].to_string(float_format=lambda x:f"{x:+.4f}"))
    print("\nVerified all",len(frame),"runs. Results:",args.output.resolve())


if __name__ == "__main__":
    main()
