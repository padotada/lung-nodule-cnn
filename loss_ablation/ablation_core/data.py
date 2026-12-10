"""Official splits, uint8 scaling, central-plane extraction and PyTorch loaders."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from .config import MODEL_NAMES

EXPECTED_COUNTS = {"train": 1158, "val": 165, "test": 310}


def validate_arrays(images, labels, expected_count=None):
    if images.ndim != 4 or images.shape[1:] != (28, 28, 28):
        raise ValueError(f"Expected images (N,28,28,28); received {images.shape}")
    if images.dtype != np.uint8:
        raise ValueError(f"Expected raw uint8 volumes; received {images.dtype}. Do not normalize twice.")
    if labels.shape != (len(images), 1) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected binary labels of shape (N,1)")
    if len(images) == 0 or (expected_count is not None and len(images) != expected_count):
        raise ValueError("Unexpected number of volumes")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_raw_splits(data_root, splits=("train", "val")):
    """Training defaults to train/val. Test is only requested explicitly later."""
    from medmnist import NoduleMNIST3D, INFO

    if not splits or len(set(splits)) != len(splits) or set(splits) - set(EXPECTED_COUNTS):
        raise ValueError("splits must contain unique official split names")
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)
    metadata = INFO["nodulemnist3d"]
    if metadata["n_samples"] != EXPECTED_COUNTS or metadata["task"] != "binary-class":
        raise ValueError("Installed dataset metadata differs from the intended release")
    raw, statistics = {}, []
    for split in splits:
        ds = NoduleMNIST3D(split=split, root=str(root), size=28, download=True)
        x, y = np.asarray(ds.imgs), np.asarray(ds.labels)
        validate_arrays(x, y, EXPECTED_COUNTS[split])
        raw[split] = (x, y)
        statistics.append({"split": split, "count": len(x), "shape": list(x.shape),
                           "dtype": str(x.dtype), "min": int(x.min()), "max": int(x.max()),
                           "class_0": int((y == 0).sum()), "class_1": int((y == 1).sum())})
    with np.load(root / "nodulemnist3d.npz", allow_pickle=False) as archive:
        archive_keys = list(archive.files)
    manifest = {"dataset": "NoduleMNIST3D", "resolution": 28,
                "archive_sha256": file_sha256(root / "nodulemnist3d.npz"),
                "archive_keys": archive_keys, "statistics": statistics,
                "source_description": metadata["description"],
                "labels": {"0": "low radiologist malignancy rating", "1": "high radiologist malignancy rating"},
                "preprocessing": "raw uint8 / 255; single center plane, three perpendicular center planes, or full volume according to model; augmentation off",
                "orientation": "Array axes; anatomical orientation unverified",
                "patient_independence": "Not independently verified; standard archive has no patient mapping"}
    return raw, manifest


def normalize_volume(volume):
    """Accept original uint8 data, explicitly rejecting already-normalized inputs."""
    volume = np.asarray(volume)
    if volume.shape != (28, 28, 28) or volume.dtype != np.uint8:
        raise ValueError("Expected one raw uint8 volume of shape (28,28,28)")
    return volume.astype(np.float32) / np.float32(255.0)


def extract_perpendicular_views(volume):
    """Normalized (D,H,W) -> (3,H,W), ordered by fixed axis 0, 1, 2."""
    if volume.shape != (28, 28, 28):
        raise ValueError("Expected (28,28,28)")
    d, h, w = (size // 2 for size in volume.shape)
    return np.stack([volume[d, :, :], volume[:, h, :], volume[:, :, w]], axis=0)


def make_multiview(volume):
    """Same raw-volume contract as the function you wrote in the walkthrough."""
    return np.ascontiguousarray(extract_perpendicular_views(normalize_volume(volume)))


def make_representation(volume, mode):
    if mode == "cnn3d":
        return np.ascontiguousarray(normalize_volume(volume)[None, ...])
    if mode == "multiview2d":
        return make_multiview(volume)
    if mode == "single2d":
        normalized = normalize_volume(volume)
        return np.ascontiguousarray(normalized[normalized.shape[0] // 2, :, :][None, ...])
    raise ValueError(f"Unknown mode {mode!r}")


class NoduleDataset(Dataset):
    """One index returns (image tensor, scalar float label, original split index)."""
    def __init__(self, images, labels, mode="cnn3d"):
        validate_arrays(images, labels)
        if mode not in MODEL_NAMES:
            raise ValueError(mode)
        self.images = images
        self.labels = labels
        self.mode = mode

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        x = torch.from_numpy(make_representation(self.images[index], self.mode))
        y = torch.tensor(self.labels[index, 0], dtype=torch.float32)
        return x, y, index


def make_loaders(raw, config, device):
    generator = torch.Generator().manual_seed(config.seed)
    loaders = {}
    for split in ("train", "val"):
        images, labels = raw[split]
        loaders[split] = DataLoader(
            NoduleDataset(images, labels, config.model), batch_size=config.batch_size,
            shuffle=(split == "train"), num_workers=0, drop_last=False,
            pin_memory=(device.type == "cuda"),
            generator=generator if split == "train" else None,
        )
    return loaders, generator
