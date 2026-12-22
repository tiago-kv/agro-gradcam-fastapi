"""Script de treinamento e validação via CLI com early stopping e seed fixa."""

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
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from tqdm import tqdm

from src.dataset import create_dataloaders
from src.model import build_model, get_device, set_seed


def parse_args() -> argparse.Namespace:
    """Lê os argumentos de linha de comando para treinamento."""
    parser = argparse.ArgumentParser(
        description="Treinamento de classificador de doenças em folhas (PlantVillage)."
    )
    parser.add_argument("--data-dir", type=str, required=True, help="Pasta com subpastas por classe.")
    parser.add_argument(
        "--arch",
        type=str,
        default="resnet18",
        choices=["resnet18", "efficientnet_b0"],
        help="Arquitetura backbone de Transfer Learning.",
    )
    parser.add_argument("--epochs", type=int, default=15, help="Número máximo de épocas.")
    parser.add_argument("--batch-size", type=int, default=32, help="Tamanho do lote.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Taxa de aprendizado inicial.")
    parser.add_argument("--patience", type=int, default=4, help="Paciência do early stopping.")
    parser.add_argument("--seed", type=int, default=42, help="Seed de reprodutibilidade.")
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="Congela os pesos do backbone e treina apenas a cabeça de classificação.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Inicializa pesos aleatórios (útil offline ou em testes).",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/best_model.pth",
        help="Caminho para salvar o melhor checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Diretório para salvar gráficos de validação.",
    )
    return parser.parse_args()


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Executa uma época de treinamento e retorna a perda média."""
    model.train()
    running_loss = 0.0
    total_samples = 0

    for images, labels in tqdm(loader, desc="Treino", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_len = images.size(0)
        running_loss += float(loss.item()) * batch_len
        total_samples += batch_len

    return running_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    """Avalia o modelo em um DataLoader e retorna loss, accuracy, macro F1 e vetores."""
    model.eval()
    running_loss = 0.0
    total_samples = 0
    all_preds: List[int] = []
    all_labels: List[int] = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)

        preds = logits.argmax(dim=1)
        batch_len = images.size(0)
        running_loss += float(loss.item()) * batch_len
        total_samples += batch_len

        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    y_true = np.array(all_labels, dtype=np.int64)
    y_pred = np.array(all_preds, dtype=np.int64)
    avg_loss = running_loss / max(total_samples, 1)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return avg_loss, acc, macro_f1, y_true, y_pred


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    output_path: Path,
    title: str = "Matriz de Confusão",
) -> None:
    """Salva a matriz de confusão como figura PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Greens", xticks_rotation=25, colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_training(
    data_dir: str | Path,
    arch: str = "resnet18",
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 1e-3,
    patience: int = 4,
    seed: int = 42,
    freeze_backbone: bool = False,
    pretrained: bool = True,
    model_path: str | Path = "models/best_model.pth",
    output_dir: str | Path = "outputs",
) -> Dict[str, float]:
    """Orquestra todo o treinamento com early stopping e salvamento do melhor modelo."""
    set_seed(seed)
    device = get_device()

    train_loader, val_loader, _test_loader, class_names = create_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        seed=seed,
    )

    model = build_model(
        arch=arch,
        num_classes=len(class_names),
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)

    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_y_true = np.array([], dtype=np.int64)
    best_y_pred = np.array([], dtype=np.int64)
    epochs_no_improve = 0

    ckpt_path = Path(model_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Treino] Dispositivo: {device} | Arquitetura: {arch} | Classes: {class_names}")

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_f1, y_true, y_pred = evaluate_epoch(
            model, val_loader, criterion, device
        )

        print(
            f"Época {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_acc = val_acc
            best_y_true = y_true
            best_y_pred = y_pred
            epochs_no_improve = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "arch": arch,
                    "class_names": class_names,
                    "seed": seed,
                    "val_acc": val_acc,
                    "val_macro_f1": val_f1,
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"[Early Stopping] Sem melhora por {patience} épocas. Encerrando.")
                break

    if best_y_true.size > 0:
        save_confusion_matrix(
            best_y_true,
            best_y_pred,
            class_names,
            out_dir / "val_confusion_matrix.png",
            title="Matriz de Confusão — Validação",
        )

    print(f"[Concluído] Melhor checkpoint salvo em {ckpt_path} (val_macro_f1={best_val_f1:.4f})")
    return {"best_val_acc": best_val_acc, "best_val_macro_f1": best_val_f1}


def main() -> None:
    args = parse_args()
    run_training(
        data_dir=args.data_dir,
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        seed=args.seed,
        freeze_backbone=args.freeze_backbone,
        pretrained=not args.no_pretrained,
        model_path=args.model_path,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
