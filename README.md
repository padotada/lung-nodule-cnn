# Lung nodule CNN implementation

This project compares a single central slice with three perpendicular central
slices from each NoduleMNIST3D volume. The implementation is organized into small
Python modules. `walkthrough.ipynb` explains and runs those same modules; your
original `lung_nodule_cnn.ipynb` is preserved.

## File organization

```text
lung-nodule-multiview-cnn/
├── README.md                    # Start here; implementation and commands
├── walkthrough.ipynb           # Interactive, step-by-step explanation
├── analysis_walkthrough.ipynb  # Inspect the five post-training analyses
├── lung_nodule_cnn.ipynb        # Your original exploratory notebook
├── requirements.txt            # Runtime dependencies
├── requirements-dev.txt        # Runtime dependencies plus pytest
├── pytest.ini                  # Limit test discovery to tests/
├── inspect_data.py             # Inspect data and save example views
├── train.py                    # Run experiments from a JSON configuration
├── evaluate.py                 # Explicit final test evaluation
├── analyze.py                  # Generate all five analyses from saved results
├── analysis_tools/
│   ├── __init__.py
│   └── reporting.py            # Plots, per-seed tables, and indexed examples
├── configs/
│   ├── smoke.json              # Two one-epoch checks
│   ├── pilot.json              # Two runs, up to five epochs each
│   └── comparison.json         # Two models × three seeds, up to 30 epochs
├── nodule_cnn/
│   ├── __init__.py             # Package setup and deterministic CUDA setting
│   ├── data.py                 # Loading, normalization, views, Dataset, loaders
│   ├── models.py               # SingleViewCNN and MultiViewCNN
│   ├── config.py               # Validated settings and JSON plan expansion
│   ├── engine.py               # Training, validation, checkpoints, run summaries
│   ├── metrics.py              # Metrics and validation threshold selection
│   ├── logging_utils.py        # Files, seeds, environment, run identities
│   └── experiments.py          # Freeze final runs and evaluate test afterward
├── tests/
│   ├── test_pipeline.py        # Synthetic checks of the complete pipeline
│   └── test_analysis.py        # Check reports, thresholds, and sample alignment
├── nodule_data/                # Existing dataset cache; ignored by Git
└── outputs/                    # Generated logs and checkpoints; ignored by Git
```

## Select the Python environment

Run these commands from this project folder in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

If PowerShell does not allow activation, invoke `.\.venv\Scripts\python.exe`
instead of `python`. Select the same interpreter as the VS Code notebook kernel.
The existing environment already has CUDA-enabled PyTorch. Install missing runtime
dependencies using `python -m pip install -r requirements.txt`; keep the working
CUDA PyTorch installation. Restart the notebook kernel after editing imported code.

## 1. Load training and validation data: `nodule_cnn/data.py`

`load_raw_splits(data_root)` constructs the official training and validation splits
with `NoduleMNIST3D(split=..., size=28, download=True)`. It returns:

```python
from pathlib import Path
from nodule_cnn.data import load_raw_splits

raw_splits, manifest = load_raw_splits(Path("nodule_data"))
train_images, train_labels = raw_splits["train"]
val_images, val_labels = raw_splits["val"]
```

`validate_arrays()` checks `(N,28,28,28)` uint8 images, `(N,1)` binary labels, and
official counts: 1,158 training and 165 validation examples. There are 310 test
examples, reserved for the final evaluation command. Arrays stay in CPU memory.
The manifest records class counts, ranges, shape, and the dataset archive hash.

## 2. Normalize each volume exactly once: `nodule_cnn/data.py`

`normalize_volume()` validates a raw uint8 `(28,28,28)` volume and computes:

```python
normalized = volume.astype(np.float32) / np.float32(255.0)
```

It rejects an already normalized float array, which prevents accidental double
scaling. The Dataset stores the original uint8 arrays and preprocesses each
requested sample. Both models use this same scaling; augmentation is off.

## 3. Extract views and make batches: `nodule_cnn/data.py`

`extract_perpendicular_views(normalized)` returns three central planes:

```python
d, h, w = (size // 2 for size in normalized.shape)
views = np.stack([
    normalized[d, :, :],
    normalized[:, h, :],
    normalized[:, :, w],
], axis=0)
```

The chosen index is 14 in all three axes. `make_multiview(raw_volume)` combines
normalization and extraction. `make_representation(raw_volume, mode)` selects
`single2d` (axis-0 plane with a channel dimension) or `multiview2d` (all planes).
Array-axis names are used because anatomical orientation is not verified.

`NoduleDataset.__getitem__()` returns `(image, label, original_index)`:

| Item | Single view | Multi view |
|---|---|---|
| Sample image | `(1,28,28)` float32 | `(3,28,28)` float32 |
| Sample label | Scalar float32 | Scalar float32 |
| Batch images | `(B,1,28,28)` | `(B,3,28,28)` |
| Batch labels | `(B,)` | `(B,)` |

`make_loaders()` shuffles training with a seeded generator and keeps validation
ordered. It uses `num_workers=0`, keeps the last smaller batch, and enables pinned
memory on CUDA. Original indices are saved with predictions for traceability.

```python
from nodule_cnn.config import ExperimentConfig
from nodule_cnn.data import make_loaders
from nodule_cnn.logging_utils import select_device

config = ExperimentConfig(model="multiview2d", batch_size=32)
device = select_device("auto")
loaders, generator = make_loaders(raw_splits, config, device)
images, labels, indices = next(iter(loaders["train"]))
```

## 4. Define both CNNs: `nodule_cnn/models.py`

`CNN2D` contains the shared architecture; `SingleViewCNN` passes `in_channels=1`
and `MultiViewCNN` passes `in_channels=3`.

| Layer group | Output shape |
|---|---|
| Conv2d(C,16,3,padding=1), ReLU, MaxPool2d(2) | `(B,16,14,14)` |
| Conv2d(16,32,3,padding=1), ReLU, MaxPool2d(2) | `(B,32,7,7)` |
| Conv2d(32,64,3,padding=1), ReLU, MaxPool2d(2) | `(B,64,3,3)` |
| AdaptiveAvgPool2d(1), Flatten | `(B,64)` |
| Linear(64,32), ReLU, Dropout(0.2) | `(B,32)` |
| Linear(32,1), reshape(-1) | `(B,)` logits |

The multi-view model uses early fusion: the planes are input channels to one CNN.
It has 25,697 trainable parameters; the single-view model has 25,409.

```python
from nodule_cnn.models import build_model

model = build_model(config.model, config.dropout).to(device)
logits = model(images.to(device))
```

Return raw logits; `BCEWithLogitsLoss` includes sigmoid internally. Apply
`logits.sigmoid()` only when reporting probabilities. `.reshape(-1)` preserves
the batch dimension for a batch of one.

## 5. Configure the experiments: `nodule_cnn/config.py` and `configs/`

`ExperimentConfig` validates settings. `load_plan()` expands the configured model
names and seeds into separate runs. Edit JSON settings instead of the training loop.

Shared starting settings are Adam, learning rate 0.001, weight decay 0.0001,
batch size 32, dropout 0.2, and early-stopping patience 7.

| Plan | Models | Seeds | Maximum epochs per run |
|---|---|---|---|
| `smoke.json` | Both | 7 | 1 |
| `pilot.json` | Both | 7 | 5 |
| `comparison.json` | Both | 7, 21, 42 | 30 |

These are starting defaults, not validated optimal hyperparameters. Use pilot
training/validation evidence to decide settings, with comparable tuning budgets.
Keep the same data, scaling, seeds, and selection rules for the model comparison.

## 6. Train and select a checkpoint: `nodule_cnn/engine.py`

`train_one_epoch()` moves a batch to the device, clears gradients, computes binary
cross entropy with logits, backpropagates, and updates Adam. It checks finite loss
and gradients. Training loss is averaged over examples, including the last batch.

`predict_probabilities()` uses evaluation mode and disabled gradients, computes
validation loss, and returns indexed labels and sigmoid probabilities.

`run_experiment()` runs those steps per epoch. The highest validation ROC-AUC
selects the best checkpoint, with lower validation loss breaking an exact tie.
Patience counts epochs without improvement. After training, it restores the best
weights and selects the threshold maximizing validation F1. The largest threshold
wins a tie. The test split is not constructed during training.

Run in this order:

```powershell
python inspect_data.py
python train.py --config configs/smoke.json --device auto
python train.py --config configs/pilot.json --device auto
```

`auto` chooses CUDA when available. Use `--device cuda` to require CUDA explicitly.
In `walkthrough.ipynb`, set `RUN_TRAINING=True` only when ready to run the pilots.

## 7. Read the logs: `logging_utils.py`, `metrics.py`, and `engine.py`

Each run lives in `outputs/<stage>/<model>_seed<seed>_<hash>/`. The hash includes
configuration, dataset archive, and package source, so changed settings/code/data
create a distinct run.

| File | Contents |
|---|---|
| `config.json` | Resolved settings, stage, source and dataset hashes |
| `data_manifest.json` | Dataset counts, class balance, range, preprocessing |
| `environment.json` | Python/packages, CPU/GPU, CUDA, precision, resume segments |
| `history.csv` | Epoch losses, validation metrics at 0.5, compute time |
| `best_checkpoint.pt` | Model selected using validation ROC-AUC |
| `last_checkpoint.pt` | Model, optimizer, history, best state, and random states |
| `validation_predictions.csv` | Original index, label, probability |
| `threshold.json` | Validation-F1-selected threshold and selection rule |
| `training_complete.json` | Best epoch, parameter count, time, validation results |
| `learning_curves.png` | Training/validation loss and validation ROC-AUC |

Metrics include ROC-AUC, average precision (AP), accuracy, precision, recall,
specificity, F1, and confusion counts. AP is average precision, not trapezoidal
precision-recall area. Completion summaries report threshold metrics at both 0.5
and the validation-selected threshold. `<stage>_validation_summary.csv` compares
completed runs. Timing measures training plus validation compute, excluding file
writes; it is not an inference benchmark.

```python
import pandas as pd
from nodule_cnn.logging_utils import read_json

# Set run_path to one of the generated run directories.
history = pd.read_csv(run_path / "history.csv")
summary = read_json(run_path / "training_complete.json")
```

Rerunning the same command resumes an incomplete run from its last complete epoch
or skips a completed run. A partial epoch reruns. Exact continuation requires the
same software/hardware. To repeat from scratch, choose a new `--output-root`.
Only one process should write a given run directory at a time.

## 8. Run the final comparison and evaluate once choices are fixed

After selecting settings using training/validation, run:

```powershell
python train.py --config configs/comparison.json --device auto
```

This freezes `outputs/final_plan.json` before training six runs. A different
finalized study needs a new output root; the frozen plan cannot be overwritten.
After all six runs finish and all choices are fixed:

```powershell
python evaluate.py --plan outputs/final_plan.json --data-root nodule_data --device auto --final-test
```

This applies the saved weights and validation thresholds, without tuning on test.
It writes per-run test predictions and metrics plus `test_summary.csv` and
`test_aggregate.csv`. Mean and sample standard deviation are calculated over seeds.
The terminal prints compact per-model tables with four decimal places, followed
by each model's mean and standard deviation in metric rows. The CSV files retain
all fields and full numeric precision.
That standard deviation describes training variation on one split, not a population
confidence interval. A teammate's 3D model should follow the same data and logging
contracts; the 3D architecture is outside this implementation.

## 9. Generate the five post-training analyses

After the final runs have saved test predictions, run:

```powershell
python analyze.py --plan outputs/final_plan.json --data-root nodule_data --split test
```

The command reads saved histories and predictions, verifies the dataset archive
and all original sample indices/labels, and writes `outputs/analysis/test/`.
It does not train, perform inference, or fit new thresholds. Every run uses its
saved validation-selected threshold. The implementation lives in `analysis_tools/`
so it does not change the training package's frozen source hash.

| Analysis | Generated file | How to read it |
|---|---|---|
| Learning curves | `learning_curves.png` | Dashed training loss, solid validation loss; validation ROC-AUC with stars at saved best epochs |
| Confusion matrices | `confusion_matrices.png` | One matrix per model/seed, with counts and percentages within each true class |
| ROC and precision-recall | `roc_pr_curves.png` | One line per model/seed, with ROC-AUC/AP and chance/prevalence references |
| Per-seed comparison | `seed_comparison.png` | Seed dots and mean ± sample SD for ROC-AUC, AP, accuracy, precision, recall, and F1 |
| Correct/error examples | `<model>_seed<seed>/error_examples.png` | TN, TP, FP, and FN examples with original indices, labels, probabilities, and all three central planes |

Error sheets select the first two original indices in each outcome category,
using a fixed rule rather than choosing visually striking cases. For single view,
axis-0 is marked as the model input; the other planes provide context only. Empty
categories are explicitly marked. These examples illustrate errors, not their
causes or population frequency. Change `--examples-per-category` from 1 to 5 to
control sheet size.

CSV files preserve the plot values: `per_seed_metrics.csv`, `aggregate_metrics.csv`,
`roc_curve_points.csv`, `pr_curve_points.csv`, `classified_predictions.csv`, and
`error_examples.csv`. Per-seed metrics include completed/best/max epochs, confusion
counts, the saved threshold, F1 at 0.5, class prevalence, and majority-class baseline
accuracy. No predictions are pooled across repeated seeds. The final PR endpoint
has no decision threshold and is empty in CSV; the ROC curve may start with an
infinite threshold. `analysis_manifest.json` records input file hashes and policies.

To inspect validation predictions instead, even before test evaluation:

```powershell
python analyze.py --plan outputs/final_plan.json --data-root nodule_data --split val
```

That report is saved separately in `outputs/analysis/val/`. A final plan and complete
training logs are required for both commands. Test analysis refuses to generate
new predictions if they have not already been saved by `evaluate.py`.

Open `analysis_walkthrough.ipynb` to generate and inspect all five analyses in
order. It is independent of the training notebook, so running all its cells does
not start training. Use `--output-root` to choose a different report directory.
Existing report files with matching names are regenerated; training/evaluation
artifacts are preserved. Keep the current test analyses descriptive, and use
training/validation evidence for any future experiment choices.

## Verification and interpretation

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Checks cover voxel coordinates, scaling, label alignment, seeded loaders, both
models including batches of one, optimizer updates, checkpoint restoration,
metrics, exact CPU resume, final-plan rules, and synthetic final evaluation.
See `VERIFICATION.md` for checks actually run in this workspace.

The labels represent low/high radiologist malignancy ratings on already cropped
nodules. Model probabilities describe that benchmark label. Patient-level
independence is not independently verified from the archive. Engineering checks,
smoke runs, and pilot validation scores are not final test performance.
