# Loss weighting follow-up

This study trains weighted-loss single-view and multi-view 2D CNNs and an
unweighted-loss full-volume 3D CNN. Each uses seeds 7, 21 and 42. Nine new runs
complete the six model/loss combinations when combined with the previous
unweighted 2D and weighted 3D runs.

The pipeline is an isolated copy under `ablation_core/`, preserving both earlier
packages and their frozen source hashes. The copied 2D and 3D architectures are
checked against the originals. `study.json` fixes all nine runs before training.
The entry point checks that every prior configuration field matches, apart from
the positive-class loss weight.

## Fixed settings

Use the official NoduleMNIST3D train/validation/test partitions (1158/165/310),
uint8 divided by 255 once, and no augmentation. Keep Adam with learning rate
0.001, weight decay 0.0001, batch size 32, maximum 100 epochs and early-stopping
patience 7. The 2D models retain dropout 0.2 and the 3D model retains its original
batch normalization and no dropout. CPU thread counts match the respective
previous runs: 20 for 2D and 2 for 3D.

Weighted BCE uses positive weight 863/295, verified against training labels only.
Unweighted BCE uses positive weight 1, equivalent to ordinary BCE. Validation
and test losses use the same weight as the corresponding training loss. Their
absolute loss values are not directly comparable across policies.

Select checkpoints by validation ROC-AUC, breaking exact ties with lower
validation loss. Restore the checkpoint, select its threshold by maximum
validation F1, and choose the largest threshold among ties. All new runs must
complete before final test inference. Report both saved-threshold metrics and
metrics at 0.5.

## Run from the repository root

```powershell
.\.venv\Scripts\python.exe -m pytest loss_ablation/tests -q -p no:cacheprovider
.\.venv\Scripts\python.exe -u loss_ablation/train.py --device cuda
.\.venv\Scripts\python.exe loss_ablation/evaluate.py --final-test --device cuda
.\.venv\Scripts\python.exe loss_ablation/analyze.py --split test
.\.venv\Scripts\python.exe loss_ablation/analyze.py --split val
.\.venv\Scripts\python.exe loss_ablation/report.py
```

Training resumes from the last complete epoch or skips complete runs. A new
configuration or changed code requires a new output root. The study manifest
records the runner, dataset and baseline-plan hashes. GPU 3D max-pooling backward
may be nondeterministic, so exact GPU repeatability is not guaranteed.

## Outputs for slides

- `results/slide_table.csv` and `slide_table.png`: all six conditions, mean and
  sample SD across three seeds.
- `results/loss_comparison.png`: loss comparisons for ROC-AUC, F1, recall and
  specificity, including each seed.
- `results/slide_notes.txt`: results, settings and interpretation.
- `results/all_per_seed_metrics.csv`: all 18 runs, selected-threshold and 0.5
  metrics, validation scores, epochs and run paths.
- `results/weighted_minus_unweighted_per_seed.csv` and the aggregate counterpart:
  paired-seed differences within each model.
- `results/verification.json`: audit of frozen sources, saved checkpoints,
  selection rules, sample alignment and recomputed metrics.
- `outputs/analysis/{val,test}/`: new-run learning curves, confusion matrices,
  ROC/PR plots and indexed correct/error examples.
- `outputs/final/`: new histories, checkpoints, predictions, thresholds and
  environment records. Previous artifacts remain in their existing directories.

This is an exploratory follow-up after inspection of earlier test results.
Within each architecture, loss weighting is the deliberate change. Matching loss
policies across architectures still leaves differences in batch normalization,
dropout, pooling, classifier structure and parameter count. Sample SD across
three seeds is not a population confidence interval. The labels are radiologist
malignancy-rating groups rather than pathology-confirmed cancer diagnoses.
