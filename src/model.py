"""Definição de modelos de Transfer Learning, dispositivo de execução e reprodutibilidade."""

from __future__ import annotations

import random
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

SupportedArch = Literal["resnet18", "efficientnet_b0"]


def set_seed(seed: int = 42) -> None:
    """Fixa as sementes aleatórias para reprodutibilidade em Python, NumPy e PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Seleciona automaticamente CUDA, MPS (Apple Silicon) ou CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(
    arch: str,
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> nn.Module:
    """Instancia uma arquitetura de Transfer Learning com cabeça configurável."""
    arch_norm = arch.lower().strip()

    if arch_norm == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model

    if arch_norm == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(
        f"Arquitetura '{arch}' não suportada. Escolha entre 'resnet18' ou 'efficientnet_b0'."
    )


def get_target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Retorna a última camada convolucional alvo para geração do mapa Grad-CAM."""
    arch_norm = arch.lower().strip()
    if arch_norm == "resnet18":
        return model.layer4[-1]
    if arch_norm == "efficientnet_b0":
        return model.features[-1]
    raise ValueError(f"Arquitetura '{arch}' não possui camada alvo mapeada.")
