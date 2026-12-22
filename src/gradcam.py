"""Implementação pura de Grad-CAM em PyTorch com gerenciamento seguro de hooks."""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.hooks import RemovableHandle

from src.dataset import IMAGENET_MEAN, IMAGENET_STD


class GradCAM:
    """Calcula mapas de ativação por gradiente (Grad-CAM) para uma camada convolucional alvo."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        """Registra os hooks de forward e backward na camada alvo."""
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._handles: List[RemovableHandle] = []

        self._handles.append(
            self.target_layer.register_forward_hook(self._forward_hook)
        )
        self._handles.append(
            self.target_layer.register_full_backward_hook(self._backward_hook)
        )

    def _forward_hook(
        self,
        _module: nn.Module,
        _inputs: Tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        self.activations = output.detach()

    def _backward_hook(
        self,
        _module: nn.Module,
        _grad_input: Tuple[torch.Tensor | None, ...],
        grad_output: Tuple[torch.Tensor | None, ...],
    ) -> None:
        if grad_output and grad_output[0] is not None:
            self.gradients = grad_output[0].detach()

    def remove_hooks(self) -> None:
        """Remove todos os hooks registrados para evitar vazamento de memória."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.remove_hooks()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, float]:
        """Gera o heatmap Grad-CAM normalizado [0, 1], a classe predita e a confiança."""
        if input_tensor.ndim == 3:
            input_tensor = input_tensor.unsqueeze(0)

        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1)
        pred_class = int(probs.argmax(dim=1).item())
        confidence = float(probs[0, pred_class].item())

        class_idx = pred_class if target_class is None else int(target_class)
        score = logits[0, class_idx]
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Hooks do Grad-CAM não capturaram ativações ou gradientes.")

        # Global Average Pooling nos gradientes -> pesos por canal
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        height, width = input_tensor.shape[2], input_tensor.shape[3]
        cam = F.interpolate(cam, size=(height, width), mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()

        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        return cam_np.astype(np.float32), pred_class, confidence


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Converte um tensor normalizado (C, H, W) em imagem RGB uint8 (H, W, 3)."""
    img = tensor.detach().cpu().clone()
    if img.ndim == 4:
        img = img.squeeze(0)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = (img * std + mean).clamp(0.0, 1.0)
    rgb = (img.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    return rgb


def overlay_heatmap(
    image_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Sobrepõe o heatmap Grad-CAM (COLORMAP_JET) à imagem RGB original."""
    heatmap_uint8 = np.uint8(np.clip(heatmap, 0.0, 1.0) * 255.0)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(image_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0.0)
    return blended
