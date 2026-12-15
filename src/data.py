"""Đọc danh sách ảnh, Dataset và DataLoader."""
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .preprocess import preprocess_ultrasound_image

SPLITS = ("train", "valid", "test")
IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


def load_splits(data_dir):
    """Đọc train/valid/test. Nhãn là tên thư mục chứa ảnh.

    Trả về ({split: DataFrame[filepath, label, label_idx]}, class_names).
    """
    splits = {}
    for split in SPLITS:
        folder = Path(data_dir) / split
        # sorted: thứ tự file không phụ thuộc filesystem, nhờ đó kết quả theo seed lặp lại được
        paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
        if not paths:
            raise FileNotFoundError(f"Không tìm thấy ảnh nào trong {folder.resolve()}")
        splits[split] = pd.DataFrame(
            {"filepath": [str(p) for p in paths], "label": [p.parent.name for p in paths]}
        )

    class_names = sorted(set().union(*(df["label"] for df in splits.values())))
    label_to_idx = {name: i for i, name in enumerate(class_names)}
    for df in splits.values():
        df["label_idx"] = df["label"].map(label_to_idx)
    return splits, class_names


def print_split_summary(splits):
    counts = {name: df["label"].value_counts() for name, df in splits.items()}
    table = pd.DataFrame(counts).fillna(0).astype(int)
    table.loc["Tổng"] = table.sum()
    print(table.to_string())


class UltrasoundDataset(Dataset):
    """Đọc ảnh -> tiền xử lý ROI (kèm augmentation nếu is_training) -> tensor."""

    def __init__(self, df, transform, is_training=False, zoom_roi=False):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.is_training = is_training
        self.zoom_roi = zoom_roi

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img_bgr = preprocess_ultrasound_image(
            row["filepath"], is_training=self.is_training, zoom_roi=self.zoom_roi
        )
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)  # backbone pretrained cần RGB
        return self.transform(Image.fromarray(img_rgb)), int(row["label_idx"])


def build_transform(image_size):
    return transforms.Compose([
        transforms.Resize(tuple(image_size)),  # giữ tỉ lệ chữ nhật cho ảnh 2 khung siêu âm
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_loader(df, cfg, is_training=False, seed=None):
    """Loader train: shuffle + augmentation theo seed. Loader valid/test: giữ nguyên thứ tự df."""
    dataset = UltrasoundDataset(
        df, build_transform(cfg.image_size), is_training=is_training, zoom_roi=cfg.zoom_roi
    )
    train_kwargs = {}
    if is_training:
        train_kwargs = {
            "shuffle": True,
            "drop_last": True,  # bỏ batch cuối bị lẻ để thống kê BatchNorm ổn định
            "worker_init_fn": seed_worker,
            "generator": torch.Generator().manual_seed(seed),
        }
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        **train_kwargs,
    )
