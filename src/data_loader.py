import os

import albumentations as A
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets

# Cấu hình chung
IMG_SIZE = 48
BATCH_SIZE = 128
NUM_CLASSES = 43
SPLIT_SEED = 42


class TrafficSignTrainDataset(Dataset):
    """Dataset train/val từ cấu trúc thư mục Train/<class_id>/*.png."""

    def __init__(self, root_dir, transform=None):
        self.data = datasets.ImageFolder(root_dir)
        self.transform = transform
        # ImageFolder sắp class theo thứ tự chữ cái (0,1,10,11,...), cần map lại về ClassId số thật.
        self.folder_idx_to_class_id = {}
        for class_name, folder_idx in self.data.class_to_idx.items():
            try:
                self.folder_idx_to_class_id[folder_idx] = int(class_name)
            except ValueError as exc:
                raise ValueError(
                    f"Tên thư mục class không hợp lệ: '{class_name}'. Kỳ vọng số nguyên 0..{NUM_CLASSES-1}."
                ) from exc

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        path, folder_idx = self.data.samples[idx]
        label = self.folder_idx_to_class_id[folder_idx]
        try:
            image = np.array(Image.open(path).convert("RGB"))
        except FileNotFoundError:
            raise
        except Exception as exc:
            raise FileNotFoundError(f"Không đọc được ảnh: {path}") from exc

        if self.transform:
            image = self.transform(image=image)["image"]

        return image, label


class TrafficSignTestDataset(Dataset):
    """Dataset test từ Test.csv (GTSRB chuẩn) + thư mục ảnh Test/."""

    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.df = pd.read_csv(os.path.join(data_dir, "Test.csv"))

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        rel_path = str(row["Path"]).replace("/", os.sep)
        image_path = os.path.join(self.data_dir, rel_path)
        label = int(row["ClassId"])

        try:
            image = np.array(Image.open(image_path).convert("RGB"))
        except FileNotFoundError:
            raise
        except Exception as exc:
            raise FileNotFoundError(f"Không đọc được ảnh test: {image_path}") from exc

        if self.transform:
            image = self.transform(image=image)["image"]

        return image, label


def get_transforms():
    """Định nghĩa bộ tăng cường dữ liệu nâng cao (Albumentations v2)."""
    train_transform = A.Compose(
        [
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.Rotate(limit=15, p=0.5),
            A.Affine(
                scale=(0.9, 1.1),
                translate_percent=(-0.1, 0.1),
                rotate=(-15, 15),
                p=0.5,
            ),
            # Giả lập điều kiện môi trường khó
            A.OneOf(
                [
                    A.RandomFog(fog_coef_range=(0.1, 0.3), alpha_coef=0.08, p=1.0),
                    A.RandomRain(p=1.0),
                    A.MotionBlur(blur_limit=5, p=1.0),
                    A.ColorJitter(
                        brightness=0.2, contrast=0.2, saturation=0.2, p=1.0
                    ),
                ],
                p=0.4,
            ),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )

    val_transform = A.Compose(
        [
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )

    return train_transform, val_transform


def get_data_loaders(data_dir=None, batch_size=BATCH_SIZE):
    # root_dir là thư mục cha của src/
    src_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(src_dir)

    if data_dir is None:
        default_data_dir = os.path.join(root_dir, "data", "archive")
        fallback_data_dir = os.path.join(src_dir, "archive")
        if os.path.isdir(default_data_dir):
            data_dir = default_data_dir
        elif os.path.isdir(fallback_data_dir):
            data_dir = fallback_data_dir
        else:
            raise FileNotFoundError(
                f"Không tìm thấy dataset archive. Đã thử: {default_data_dir}"
            )

    train_data_dir = os.path.join(data_dir, "Train")
    test_data_dir = os.path.join(data_dir, "Test")
    test_csv_path = os.path.join(data_dir, "Test.csv")
    if (
        not os.path.isdir(train_data_dir)
        or not os.path.isdir(test_data_dir)
        or not os.path.isfile(test_csv_path)
    ):
        raise FileNotFoundError(
            "Dataset không hợp lệ. Cần có Train/, Test/ và Test.csv trong data/archive."
        )

    train_trans, val_trans = get_transforms()

    # Tạo 2 dataset dùng chung dữ liệu nhưng khác transform để tránh ghi đè transform.
    full_train_dataset = TrafficSignTrainDataset(train_data_dir, transform=train_trans)
    full_val_dataset = TrafficSignTrainDataset(train_data_dir, transform=val_trans)

    total_size = len(full_train_dataset)
    train_size = int(0.8 * total_size)
    val_size = total_size - train_size
    generator = torch.Generator().manual_seed(SPLIT_SEED)
    indices = torch.randperm(total_size, generator=generator).tolist()
    train_indices = indices[:train_size]
    val_indices = indices[train_size : train_size + val_size]

    train_dataset = Subset(full_train_dataset, train_indices)
    val_dataset = Subset(full_val_dataset, val_indices)
    test_dataset = TrafficSignTestDataset(data_dir, transform=val_trans)

    pin_memory = torch.cuda.is_available()
    num_workers = 0 if os.name == "nt" else 2
    persistent_workers = num_workers > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    return train_loader, val_loader, test_loader
