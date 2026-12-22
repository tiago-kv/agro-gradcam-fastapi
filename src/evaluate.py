"""Avaliação no conjunto de teste e geração da grade visual de Grad-CAM."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report

from src.dataset import create_dataloaders
from src.gradcam import GradCAM, denormalize_image, overlay_heatmap
from src.model import build_model, get_device, get_target_layer, set_seed
from src.train import evaluate_epoch, save_confusion_matrix


def parse_args() -> argparse.Namespace:
    """Lê os argumentos de linha de comando para avaliação e Grad-CAM."""
    parser = argparse.ArgumentParser(
        description="Avaliação no conjunto de teste e geração de grade Grad-CAM."
    )
    parser.add_argument("--data-dir", type=str, required=True, help="Pasta com subpastas por classe.")
    parser.add_argument(
        "--arch",
        type=str,
        default="resnet18",
        choices=["resnet18", "efficientnet_b0"],
        help="Arquitetura utilizada no treinamento.",
    )
    parser.add_argument("--epochs", type=int, default=1, help="Mantido por compatibilidade de CLI.")
    parser.add_argument("--batch-size", type=int, default=32, help="Tamanho do lote de avaliação.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Mantido por compatibilidade de CLI.")
    parser.add_argument("--seed", type=int, default=42, help="Seed para reproduzir o mesmo split.")
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/best_model.pth",
        help="Caminho do checkpoint treinado.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Diretório de saída das figuras.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=8,
        help="Quantidade máxima de amostras exibidas na grade Grad-CAM.",
    )
    return parser.parse_args()


def _select_samples_for_grid(
    test_loader: torch.utils.data.DataLoader,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    max_samples: int = 8,
) -> List[Tuple[torch.Tensor, int, int]]:
    """Seleciona um mix balanceado de acertos e erros do conjunto de teste."""
    dataset = test_loader.dataset
    wrong_indices = [i for i, (yt, yp) in enumerate(zip(y_true, y_pred)) if yt != yp]
    right_indices = [i for i, (yt, yp) in enumerate(zip(y_true, y_pred)) if yt == yp]

    n_wrong = min(len(wrong_indices), max_samples // 2)
    n_right = min(len(right_indices), max_samples - n_wrong)
    selected_indices = wrong_indices[:n_wrong] + right_indices[:n_right]

    if len(selected_indices) < max_samples:
        remaining = [i for i in range(len(dataset)) if i not in selected_indices]
        selected_indices.extend(remaining[: max_samples - len(selected_indices)])

    selected: List[Tuple[torch.Tensor, int, int]] = []
    for idx in selected_indices:
        img_tensor, true_label = dataset[idx]
        selected.append((img_tensor, int(true_label), int(y_pred[idx])))
    return selected


def generate_gradcam_grid(
    model: nn.Module,
    arch: str,
    test_loader: torch.utils.data.DataLoader,
    class_names: List[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    device: torch.device,
    output_path: Path,
    max_samples: int = 8,
) -> int:
    """Gera e salva a grade com imagens originais e heatmaps Grad-CAM."""
    samples = _select_samples_for_grid(test_loader, y_true, y_pred, max_samples=max_samples)
    if not samples:
        raise ValueError("Nenhuma amostra disponível no conjunto de teste para Grad-CAM.")

    target_layer = get_target_layer(model, arch)
    n_samples = len(samples)
    fig, axes = plt.subplots(n_samples, 2, figsize=(8.5, 3.0 * n_samples))
    if n_samples == 1:
        axes = np.expand_dims(axes, axis=0)

    with GradCAM(model, target_layer) as cam:
        for row_idx, (img_tensor, true_idx, _) in enumerate(samples):
            inp = img_tensor.unsqueeze(0).to(device)
            heatmap, pred_idx, conf = cam.generate(inp)

            rgb = denormalize_image(img_tensor)
            overlay = overlay_heatmap(rgb, heatmap, alpha=0.45)

            is_correct = pred_idx == true_idx
            status_tag = "ACERTO" if is_correct else "ERRO"
            title_color = "#15803d" if is_correct else "#b91c1c"

            axes[row_idx, 0].imshow(rgb)
            axes[row_idx, 0].set_title(f"Original | Real: {class_names[true_idx]}", fontsize=10)
            axes[row_idx, 0].axis("off")

            axes[row_idx, 1].imshow(overlay)
            axes[row_idx, 1].set_title(
                f"Grad-CAM [{status_tag}] | Pred: {class_names[pred_idx]} ({conf:.1%})",
                fontsize=10,
                color=title_color,
            )
            axes[row_idx, 1].axis("off")

        remaining_hooks = len(cam._handles)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return remaining_hooks


def run_evaluation(
    data_dir: str | Path,
    arch: str = "resnet18",
    batch_size: int = 32,
    seed: int = 42,
    model_path: str | Path = "models/best_model.pth",
    output_dir: str | Path = "outputs",
    max_samples: int = 8,
) -> Dict[str, float]:
    """Carrega o checkpoint, avalia no teste e gera matriz de confusão + grade Grad-CAM."""
    set_seed(seed)
    device = get_device()

    ckpt = torch.load(Path(model_path), map_location=device, weights_only=False)
    ckpt_arch = ckpt.get("arch", arch)
    ckpt_classes = ckpt.get("class_names")

    _train_loader, _val_loader, test_loader, class_names = create_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        seed=seed,
    )
    if ckpt_classes is not None:
        class_names = ckpt_classes

    model = build_model(
        arch=ckpt_arch,
        num_classes=len(class_names),
        pretrained=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc, test_f1, y_true, y_pred = evaluate_epoch(
        model, test_loader, criterion, device
    )

    print(
        f"[Teste] loss={test_loss:.4f} | accuracy={test_acc:.4f} | macro_f1={test_f1:.4f}"
    )
    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(class_names))),
            target_names=class_names,
            zero_division=0,
        )
    )

    out_dir = Path(output_dir)
    save_confusion_matrix(
        y_true,
        y_pred,
        class_names,
        out_dir / "test_confusion_matrix.png",
        title="Matriz de Confusão — Teste",
    )

    gradcam_path = out_dir / "gradcam_grid.png"
    generate_gradcam_grid(
        model=model,
        arch=ckpt_arch,
        test_loader=test_loader,
        class_names=class_names,
        y_true=y_true,
        y_pred=y_pred,
        device=device,
        output_path=gradcam_path,
        max_samples=max_samples,
    )
    print(f"[Grad-CAM] Grade salva em {gradcam_path}")
    return {"test_loss": test_loss, "test_acc": test_acc, "test_macro_f1": test_f1}


def main() -> None:
    args = parse_args()
    run_evaluation(
        data_dir=args.data_dir,
        arch=args.arch,
        batch_size=args.batch_size,
        seed=args.seed,
        model_path=args.model_path,
        output_dir=args.output_dir,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
