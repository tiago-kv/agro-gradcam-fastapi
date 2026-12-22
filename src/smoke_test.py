"""Smoke test ponta a ponta com imagens sintéticas temporárias."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Dict, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image

from src.evaluate import run_evaluation
from src.gradcam import GradCAM
from src.model import build_model, get_target_layer
from src.train import run_training


def _generate_synthetic_dataset(root: Path, samples_per_class: int = 12) -> None:
    """Cria imagens sintéticas de folhas em 3 classes para validar o pipeline."""
    rng = np.random.default_rng(42)
    class_palettes: Dict[str, Tuple[int, int, int]] = {
        "Potato___Healthy": (55, 145, 55),
        "Potato___Early_blight": (135, 110, 45),
        "Potato___Late_blight": (90, 65, 55),
    }

    for class_name, base_rgb in class_palettes.items():
        class_dir = root / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(samples_per_class):
            img_arr = np.zeros((128, 128, 3), dtype=np.uint8)
            img_arr[:, :] = base_rgb
            noise = rng.integers(-20, 21, size=(128, 128, 3))
            img_arr = np.clip(img_arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            # Desenha uma mancha característica para dar sinal espacial ao Grad-CAM
            cx, cy = int(rng.integers(32, 96)), int(rng.integers(32, 96))
            img_arr[cx - 12 : cx + 12, cy - 12 : cy + 12] = (200, 180, 60)
            Image.fromarray(img_arr).save(class_dir / f"leaf_{idx:03d}.png")


def run_smoke_test() -> None:
    """Executa dataset -> modelo -> treino -> avaliação -> Grad-CAM -> checagem de hooks."""
    outputs_dir = PROJECT_ROOT / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        data_dir = tmp_path / "synthetic_plantvillage"
        model_path = tmp_path / "best_model.pth"

        _generate_synthetic_dataset(data_dir, samples_per_class=12)

        train_metrics = run_training(
            data_dir=data_dir,
            arch="resnet18",
            epochs=2,
            batch_size=8,
            lr=1e-3,
            patience=2,
            seed=42,
            pretrained=False,
            model_path=model_path,
            output_dir=outputs_dir,
        )
        assert model_path.exists(), "Checkpoint best_model.pth não foi gerado."

        eval_metrics = run_evaluation(
            data_dir=data_dir,
            arch="resnet18",
            batch_size=8,
            seed=42,
            model_path=model_path,
            output_dir=outputs_dir,
            max_samples=6,
        )

        gradcam_grid = outputs_dir / "gradcam_grid.png"
        test_cm = outputs_dir / "test_confusion_matrix.png"
        assert gradcam_grid.exists() and gradcam_grid.stat().st_size > 0, (
            "outputs/gradcam_grid.png não foi gerado."
        )
        assert test_cm.exists() and test_cm.stat().st_size > 0, (
            "outputs/test_confusion_matrix.png não foi gerado."
        )

        # Verifica explicitamente remoção dos hooks
        model = build_model("resnet18", num_classes=3, pretrained=False)
        target_layer = get_target_layer(model, "resnet18")
        with GradCAM(model, target_layer) as cam:
            assert len(cam._handles) == 2, "Esperados 2 hooks ativos durante o contexto."
        assert len(cam._handles) == 0, "Hooks do Grad-CAM não foram removidos após saída."

        print(
            "[SMOKE TEST OK] "
            f"val_f1={train_metrics['best_val_macro_f1']:.4f} | "
            f"test_acc={eval_metrics['test_acc']:.4f} | "
            f"test_f1={eval_metrics['test_macro_f1']:.4f} | "
            f"grid={gradcam_grid}"
        )


if __name__ == "__main__":
    run_smoke_test()
