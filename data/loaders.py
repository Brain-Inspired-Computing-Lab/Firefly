"""Subject-independent biomedical time-series data loaders (PTB, ADFTD, PTB-XL).

Follows the subject-independent splitting protocol of Medformer (Wang et al., 2024)
and SpikeMamba (Lee et al., MICCAI 2026):
  - PTB    (2-class ECG: Healthy, MI):                    55% / 15% / 30% subject split
  - ADFTD  (3-class EEG: CN, FTD, AD):                    60% / 20% / 20% subject split
  - PTB-XL (5-class ECG: Normal, MI, STTC, CD, HYP):      60% / 20% / 20% subject split

Dataset files are not distributed in this repository. Place preprocessed ``Feature/``
and ``Label/label.npy`` directories under ``./data/<DATASET>/``.
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from natsort import natsorted
from sklearn.utils import shuffle
from torch.utils.data import DataLoader, Dataset


DATASET_DEFAULTS: Dict[str, Dict] = {
    "ptb": {
        "default_path": "./data/PTB",
        "num_classes": 2,
        "class_names": ["Healthy", "MI"],
        "split": (0.55, 0.70),
        "default_V_th": 1.0,
    },
    "adftd": {
        "default_path": "./data/ADFTD",
        "num_classes": 3,
        "class_names": ["CN", "FTD", "AD"],
        "split": (0.60, 0.80),
        "default_V_th": 1.0,
    },
    "ptbxl": {
        "default_path": "./data/PTB-XL",
        "num_classes": 5,
        "class_names": ["Normal", "MI", "STTC", "CD", "HYP"],
        "split": (0.60, 0.80),
        "default_V_th": 1.25,
    },
}


def normalize_batch_ts(batch: np.ndarray) -> np.ndarray:
    """Per-window, per-channel z-score normalization for shape (N, L, C)."""
    mean = batch.mean(axis=1, keepdims=True)
    std = batch.std(axis=1, keepdims=True)
    std[std == 0] = 1.0
    return (batch - mean) / std


class SubjectWiseDataset(Dataset):
    """Subject-independent time-series dataset reading ``Feature/*.npy`` + ``Label/label.npy``."""

    def __init__(
        self,
        root_path: str,
        num_classes: int,
        split: Tuple[float, float],
        flag: Optional[str] = None,
    ):
        self.root_path = root_path
        self.data_path = os.path.join(root_path, "Feature")
        self.label_path = os.path.join(root_path, "Label", "label.npy")

        if not os.path.isdir(self.data_path) or not os.path.isfile(self.label_path):
            raise FileNotFoundError(
                f"Expected '{self.data_path}' and '{self.label_path}'. "
                "See README.md for dataset download and directory layout instructions."
            )

        a, b = split
        self.train_ids, self.val_ids, self.test_ids = self._split_subjects(
            self.label_path, num_classes, a, b
        )
        self.X, self.y = self._load_split(flag)
        self.X = normalize_batch_ts(self.X)

        self.max_seq_len = int(self.X.shape[1])
        self.num_channels = int(self.X.shape[2])
        self.num_classes = int(num_classes)

    @staticmethod
    def _split_subjects(
        label_path: str, num_classes: int, a: float, b: float
    ) -> Tuple[List[int], List[int], List[int]]:
        data_list = np.load(label_path)
        train_ids: List[int] = []
        val_ids: List[int] = []
        test_ids: List[int] = []
        for cls in range(num_classes):
            cls_ids = list(data_list[np.where(data_list[:, 0] == cls)][:, 1])
            n_tr = int(a * len(cls_ids))
            n_va = int(b * len(cls_ids))
            train_ids.extend(cls_ids[:n_tr])
            val_ids.extend(cls_ids[n_tr:n_va])
            test_ids.extend(cls_ids[n_va:])
        return train_ids, val_ids, test_ids

    def _load_split(self, flag: Optional[str]) -> Tuple[np.ndarray, np.ndarray]:
        subject_label = np.load(self.label_path)
        filenames = natsorted(os.listdir(self.data_path))

        if flag == "TRAIN":
            id_set = set(self.train_ids)
        elif flag == "VAL":
            id_set = set(self.val_ids)
        elif flag == "TEST":
            id_set = set(self.test_ids)
        else:
            id_set = set(subject_label[:, 1])

        feature_list = []
        label_list = []
        for j, fname in enumerate(filenames):
            if (j + 1) not in id_set:
                continue
            trial_label = subject_label[j]
            subject_feature = np.load(os.path.join(self.data_path, fname))
            for trial_feature in subject_feature:
                feature_list.append(trial_feature)
                label_list.append(trial_label)

        X = np.asarray(feature_list)
        y = np.asarray(label_list)
        X, y = shuffle(X, y, random_state=42)
        return X, y[:, 0]

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.X[index]).float(),
            torch.tensor(self.y[index], dtype=torch.long),
        )

    def __len__(self) -> int:
        return len(self.y)


def get_dataloaders(
    dataset: str,
    root_path: Optional[str] = None,
    batch_size: int = 32,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
    """Create subject-independent train/val/test DataLoaders for PTB, ADFTD, or PTB-XL."""
    key = dataset.lower()
    if key not in DATASET_DEFAULTS:
        raise ValueError(
            f"Unknown dataset {dataset!r}. Choose from {list(DATASET_DEFAULTS)}."
        )
    meta = DATASET_DEFAULTS[key]
    data_root = root_path or meta["default_path"]
    num_classes = meta["num_classes"]
    split = meta["split"]

    train_ds = SubjectWiseDataset(data_root, num_classes, split, flag="TRAIN")
    val_ds = SubjectWiseDataset(data_root, num_classes, split, flag="VAL")
    test_ds = SubjectWiseDataset(data_root, num_classes, split, flag="TEST")

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )

    info = {
        "dataset": key,
        "num_channels": train_ds.num_channels,
        "seq_len": train_ds.max_seq_len,
        "num_classes": num_classes,
        "class_names": meta["class_names"],
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "test_size": len(test_ds),
    }
    return train_loader, val_loader, test_loader, info


def get_ptb_dataloaders(root_path: str = "./data/PTB", batch_size: int = 32, num_workers: int = 4):
    return get_dataloaders("ptb", root_path=root_path, batch_size=batch_size, num_workers=num_workers)


def get_adftd_dataloaders(root_path: str = "./data/ADFTD", batch_size: int = 32, num_workers: int = 4):
    return get_dataloaders("adftd", root_path=root_path, batch_size=batch_size, num_workers=num_workers)


def get_ptbxl_dataloaders(root_path: str = "./data/PTB-XL", batch_size: int = 32, num_workers: int = 4):
    return get_dataloaders("ptbxl", root_path=root_path, batch_size=batch_size, num_workers=num_workers)
