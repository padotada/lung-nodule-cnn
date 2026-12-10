"""Inspect train/validation counts, plot training views, and check both input shapes."""
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
import pandas as pd
from torch.utils.data import DataLoader
from nodule_cnn.data import NoduleDataset, load_raw_splits, make_multiview
from nodule_cnn.logging_utils import write_csv, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("nodule_data"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/inspection"))
    args = parser.parse_args()
    raw, manifest = load_raw_splits(args.data_root)
    args.output_root.mkdir(parents=True, exist_ok=True)
    statistics = pd.DataFrame(manifest["statistics"])
    print(statistics.to_string(index=False))
    write_json(args.output_root / "dataset_manifest.json", manifest)
    write_csv(args.output_root / "split_counts.csv", statistics)
    images, labels = raw["train"]
    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    # Prespecified training indices: first nodule of each class.
    for row, label in enumerate((0, 1)):
        index = int((labels[:, 0] == label).nonzero()[0][0])
        for axis, plane in enumerate(make_multiview(images[index])):
            axes[row, axis].imshow(plane, cmap="gray", vmin=0, vmax=1)
            axes[row, axis].set_title(f"train #{index}, y={label}, axis-{axis}")
            axes[row, axis].axis("off")
    fig.tight_layout()
    fig.savefig(args.output_root / "training_views.png", dpi=150)
    plt.close(fig)
    for mode in ("single2d", "multiview2d"):
        loader = DataLoader(NoduleDataset(images, labels, mode), batch_size=32)
        x, y, indices = next(iter(loader))
        print(mode, "images:", tuple(x.shape), "labels:", tuple(y.shape), "dtype:", x.dtype)
    print("Inspection files:", args.output_root.resolve())


if __name__ == "__main__":
    main()
