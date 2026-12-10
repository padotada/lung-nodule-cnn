# Full-volume 3D CNN

This folder contains an isolated training, validation and final-evaluation pipeline
for the model from `padotada/lung-nodule-cnn`, branch `feat/3d-cnn`, commit
`2edd587454f62c3b1a6f0da89e5a4d0cbbcfef71`. The original branch files are preserved
in `branch_original/`; `source.json` records the adaptation. The original 2D package
and results remain in their existing locations.

## Model and protocol

The input is the entire normalized volume, shape `(B,1,28,28,28)`. Three Conv3d
blocks use 16, 32 and 64 channels, each followed by BatchNorm3d and ReLU. The first
two blocks have MaxPool3d(2). Global average pooling and a linear layer produce one
logit per volume, including batches of one (69,953 trainable parameters). Architecture and state-dict keys match
the branch model exactly.

The official dataset splits contain 1,158 training, 165 validation and 310 test
nodules. Raw uint8 data is divided by 255 exactly once. Augmentation is disabled.
The branch's class-weighted BCE is retained: positive weight is 863/295, computed
only from training labels. The training entry point verifies this ratio. Validation
and test losses use that same training-derived weight.

The final configuration uses seeds 7, 21 and 42; Adam with learning rate 0.001 and
weight decay 0.0001; batch size 32; a maximum of 100 epochs; patience 7. These shared
settings match the latest 2D study at `outputs/epochs100`. Relative to the branch,
this changes the 50-epoch default, patience 10 and zero weight decay. There is no
dropout in the branch architecture.

Checkpoints maximize validation ROC-AUC; lower validation loss breaks an exact tie.
Each restored checkpoint gets a threshold maximizing validation F1, choosing the
largest tied threshold. All three configurations are frozen before final training.
Final evaluation requires every run to be complete, then applies the saved weights
and thresholds to test. Test scores do not drive checkpoint or threshold selection.

The comparison is between model recipes: 3D retains class weighting and batch
normalization, while the existing 2D models use unweighted BCE and dropout 0.2.
Differences cannot be attributed solely to input dimensionality.

## Run from the repository root

Use the existing CUDA Python environment. No additional dependencies are needed.

```powershell
.\.venv\Scripts\python.exe cnn3d/train.py --config cnn3d/configs/smoke.json --device cuda --cpu-threads 2
.\.venv\Scripts\python.exe cnn3d/train.py --config cnn3d/configs/comparison.json --device cuda --cpu-threads 2
.\.venv\Scripts\python.exe cnn3d/evaluate.py --final-test --device cuda
.\.venv\Scripts\python.exe cnn3d/analyze.py --split test
.\.venv\Scripts\python.exe cnn3d/prepare_results.py
```

Training resumes from the last complete epoch or skips completed runs. Evaluation
reuses existing test artifacts. A different frozen study requires a new
`--output-root`, followed by the corresponding `--plan` for evaluation and analysis.
All default paths assume commands are run from the repository root.

## Results for slides

`results/slide_notes.txt` contains results, settings and interpretation notes.
`results/slide_table.csv` and `slide_table.png` provide the three-model comparison;
`model_comparison.png` shows mean/sample SD and individual seeds; and
`roc_comparison.png` shows all per-seed ROC curves. These use the existing
100-epoch-cap 2D study, matching the current presentation's source data.
Copies of the 3D learning curves, confusion matrices and ROC/PR curves are also
included in `results/` with a `3d_` filename prefix.

`outputs/analysis/test/` contains 3D learning curves, confusion matrices, ROC/PR
curves, per-seed metrics and indexed correct/error examples. The three central
planes shown in example sheets are views into the full 3D input.

`outputs/final/` contains per-seed histories, best/last checkpoints, validation and
test predictions, thresholds, metrics and environments. `outputs/test_summary.csv`
contains full per-seed test metrics; `outputs/test_aggregate.csv` contains means
and sample SD. `results/results_manifest.json` records source prediction hashes.
Generated outputs/results are ignored by Git and can be regenerated locally.

Sample SD across three seeds describes training variation on one fixed split; it
is not a population confidence interval. Timing includes training and validation
compute, including kernel warmup, but excludes checkpoint I/O and startup. It is
not an inference benchmark; CPU thread counts differ from the prior 2D runs.

Fixed seeds and deterministic kernels are requested where supported. CUDA
MaxPool3d backward has no deterministic implementation in this PyTorch build, so
the pipeline uses warn-only mode and records the limitation. GPU runs and resumed
GPU training are not guaranteed to be bitwise identical. The CPU resume test is
exact.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest cnn3d/tests -q -p no:cacheprovider
.\.venv\Scripts\python.exe cnn3d/verify_results.py
```

Synthetic tests cover full-volume scaling and label/index alignment, exact forward
equivalence to the branch architecture, class-weighted loss, interrupted training
and exact CPU resume, frozen-plan enforcement and saved-threshold test evaluation.
They use synthetic arrays and do not inspect real test performance.
The separate results audit checks frozen-source identity, saved checkpoints,
validation selection rules and metrics recomputed from saved test predictions.
