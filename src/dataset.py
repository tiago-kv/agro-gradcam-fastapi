"""Módulo de carregamento, pré-processamento e split estratificado sem data leakage."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
VALID_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


class PlantLeafDataset(Dataset):
    """Dataset PyTorch para imagens de folhas carregadas sob demanda."""

    def __init__(
        self,
        samples: Sequence[Tuple[Path, int]],
        transform: transforms.Compose | None = None,
    ) -> None:
        """Inicializa o dataset com pares (caminho_imagem, rotulo_inteiro)."""
        self.samples: List[Tuple[Path, int]] = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
        if self.transform is not None:
            rgb_img = self.transform(rgb_img)
        return rgb_img, label


def discover_samples(data_dir: Path) -> Tuple[List[Tuple[Path, int]], List[str]]:
    """Descobre imagens organizadas em subpastas por classe dentro de ``data_dir``."""
    root = Path(data_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Diretório de dados não encontrado: {root}")

    class_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    if len(class_dirs) < 2:
        raise ValueError(
            f"São necessárias pelo menos 2 pastas de classes em {root}. "
            f"Encontradas: {[d.name for d in class_dirs]}"
        )

    class_names: List[str] = [d.name for d in class_dirs]
    class_to_idx: Dict[str, int] = {name: i for i, name in enumerate(class_names)}

    samples: List[Tuple[Path, int]] = []
    for class_dir in class_dirs:
        label = class_to_idx[class_dir.name]
        files = sorted(
            p
            for p in class_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
        )
        for file_path in files:
            samples.append((file_path, label))

    if not samples:
        raise ValueError(f"Nenhuma imagem válida encontrada em {root}.")

    return samples, class_names


def stratified_split(
    samples: Sequence[Tuple[Path, int]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]], List[Tuple[Path, int]]]:
    """Divide os caminhos das imagens em treino/val/teste estratificados antes de qualquer transform."""
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"As proporções devem somar 1.0 (recebido: {total:.4f}).")

    labels = [label for _, label in samples]
    train_samples, temp_samples, _, temp_labels = train_test_split(
        list(samples),
        labels,
        test_size=(1.0 - train_ratio),
        stratify=labels,
        random_state=seed,
    )

    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_samples, test_samples = train_test_split(
        temp_samples,
        test_size=relative_test_ratio,
        stratify=temp_labels,
        random_state=seed,
    )
    return train_samples, val_samples, test_samples


def build_transforms(img_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    """Constrói pipelines de transformação separados para treino (com augmentation) e avaliação."""
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.80, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


def create_dataloaders(
    data_dir: Path | str,
    batch_size: int = 32,
    img_size: int = 224,
    seed: int = 42,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """Cria DataLoaders estratificados de treino, validação e teste sem data leakage."""
    samples, class_names = discover_samples(Path(data_dir))
    train_samples, val_samples, test_samples = stratified_split(samples, seed=seed)

    train_tf, eval_tf = build_transforms(img_size=img_size)

    train_ds = PlantLeafDataset(train_samples, transform=train_tf)
    val_ds = PlantLeafDataset(val_samples, transform=eval_tf)
    test_ds = PlantLeafDataset(test_samples, transform=eval_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    return train_loader, val_loader, test_loader, class_names
