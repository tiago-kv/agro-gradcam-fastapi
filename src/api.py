"""API REST em FastAPI para inferência de doenças foliares e explicabilidade Grad-CAM."""

from __future__ import annotations

import base64
import io
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from src.dataset import build_transforms
from src.gradcam import GradCAM, denormalize_image, overlay_heatmap
from src.model import build_model, get_device, get_target_layer

DEFAULT_MODEL_PATH = Path(os.getenv("MODEL_PATH", PROJECT_ROOT / "models" / "best_model.pth"))


class PredictionResponse(BaseModel):
    """Schema de resposta JSON para predição com explicabilidade Grad-CAM."""

    predicted_class: str
    confidence: float
    probabilities: Dict[str, float]
    arch: str
    gradcam_overlay_base64: str


class ModelBundle:
    """Mantém modelo carregado, arquitetura, classes e pipeline de pré-processamento."""

    def __init__(
        self,
        model: torch.nn.Module,
        arch: str,
        class_names: List[str],
        device: torch.device,
    ) -> None:
        self.model = model
        self.arch = arch
        self.class_names = class_names
        self.device = device
        _, self.eval_transform = build_transforms(img_size=224)


_bundle: Optional[ModelBundle] = None


def load_model_bundle(model_path: Path = DEFAULT_MODEL_PATH) -> ModelBundle:
    """Carrega o checkpoint salvo em disco para inferência em memória."""
    if not model_path.exists():
        raise FileNotFoundError(f"Checkpoint não encontrado em: {model_path}")

    device = get_device()
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    arch = str(ckpt.get("arch", "resnet18"))
    class_names = list(ckpt["class_names"])

    model = build_model(arch=arch, num_classes=len(class_names), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return ModelBundle(model=model, arch=arch, class_names=class_names, device=device)


def set_model_bundle(bundle: Optional[ModelBundle]) -> None:
    """Permite injetar um bundle em testes unitários sem depender de arquivo .pth."""
    global _bundle
    _bundle = bundle


def get_model_bundle() -> ModelBundle:
    """Retorna o bundle ativo ou carrega sob demanda."""
    global _bundle
    if _bundle is None:
        _bundle = load_model_bundle(DEFAULT_MODEL_PATH)
    return _bundle


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Carrega o modelo na inicialização da API se o checkpoint estiver presente."""
    if DEFAULT_MODEL_PATH.exists() and _bundle is None:
        set_model_bundle(load_model_bundle(DEFAULT_MODEL_PATH))
    yield


app = FastAPI(
    title="Agro Grad-CAM API",
    description=(
        "API de Visão Computacional explicável para diagnóstico de doenças em folhas "
        "(PlantVillage) com mapas de calor Grad-CAM."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _read_image_tensor(file_bytes: bytes, bundle: ModelBundle) -> torch.Tensor:
    """Converte bytes de imagem enviada em tensor normalizado (1, 3, 224, 224)."""
    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            rgb = img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Arquivo enviado não é uma imagem válida.") from exc

    tensor = bundle.eval_transform(rgb).unsqueeze(0).to(bundle.device)
    return tensor


def _run_inference_and_gradcam(
    bundle: ModelBundle,
    input_tensor: torch.Tensor,
) -> tuple[str, float, Dict[str, float], bytes]:
    """Executa predição, calcula probabilidades e gera PNG com Grad-CAM sobreposto."""
    with torch.no_grad():
        logits = bundle.model(input_tensor)
        probs_tensor = F.softmax(logits, dim=1)[0]

    probs_dict = {
        cname: round(float(probs_tensor[idx].item()), 6)
        for idx, cname in enumerate(bundle.class_names)
    }

    target_layer = get_target_layer(bundle.model, bundle.arch)
    with GradCAM(bundle.model, target_layer) as cam:
        heatmap, pred_idx, confidence = cam.generate(input_tensor)

    rgb_uint8 = denormalize_image(input_tensor)
    overlay_rgb = overlay_heatmap(rgb_uint8, heatmap, alpha=0.45)

    buf = io.BytesIO()
    Image.fromarray(overlay_rgb).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    return bundle.class_names[pred_idx], float(confidence), probs_dict, png_bytes


HOME_HTML = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Agro Grad-CAM — Diagnóstico Foliar Explicável</title>
  <style>
    :root {
      --bg: #FAF8F5;
      --card: #FFFFFF;
      --text: #18181B;
      --muted: #52525B;
      --border: #E4E2DD;
      --green: #15803D;
      --green-soft: #ECFDF5;
      --accent: #9A3412;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
      line-height: 1.5;
    }
    .container { max-width: 960px; margin: 0 auto; padding: 28px 20px 56px; }
    header {
      display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between;
      gap: 12px; padding-bottom: 18px; border-bottom: 1px solid var(--border); margin-bottom: 28px;
    }
    h1 { margin: 0; font-size: 26px; font-weight: 700; letter-spacing: -0.02em; }
    .subtitle { color: var(--muted); font-size: 14px; margin-top: 4px; }
    .api-link {
      font-size: 13px; color: var(--muted); text-decoration: none;
      border: 1px solid var(--border); padding: 6px 12px; border-radius: 6px; background: var(--card);
    }
    .api-link:hover { border-color: var(--text); color: var(--text); }
    .upload-box {
      background: var(--card); border: 2px dashed #CBD5E1; border-radius: 12px;
      padding: 32px 20px; text-align: center; cursor: pointer; transition: border-color 0.2s, background 0.2s;
    }
    .upload-box.drag { border-color: var(--green); background: var(--green-soft); }
    .upload-btn {
      display: inline-block; margin-top: 12px; background: var(--green); color: #fff;
      border: none; padding: 10px 20px; border-radius: 8px; font-size: 14px; font-weight: 600; cursor: pointer;
    }
    .upload-btn:hover { opacity: 0.92; }
    .status { margin-top: 14px; font-size: 13px; color: var(--muted); min-height: 20px; }
    .error { color: #B91C1C; font-weight: 500; }
    .results {
      display: none; margin-top: 28px; gap: 20px;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    }
    .results.visible { display: grid; }
    .card {
      background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px;
    }
    .card h2 { margin: 0 0 12px; font-size: 15px; color: var(--muted); font-weight: 600; }
    .img-frame {
      width: 100%; aspect-ratio: 1 / 1; object-fit: contain;
      background: #F8FAFC; border: 1px solid var(--border); border-radius: 8px;
    }
    .diag-badge {
      display: inline-block; font-size: 12px; font-weight: 600; padding: 4px 10px;
      border-radius: 999px; background: var(--green-soft); color: var(--green); margin-bottom: 8px;
    }
    .diag-title { font-size: 22px; font-weight: 700; margin: 0 0 4px; }
    .diag-conf { font-size: 14px; color: var(--muted); margin-bottom: 18px; }
    .prob-row { margin-bottom: 10px; }
    .prob-head { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 4px; }
    .bar-bg { width: 100%; height: 8px; background: #E2E8F0; border-radius: 999px; overflow: hidden; }
    .bar-fill { height: 100%; background: var(--green); border-radius: 999px; }
    .bar-fill.secondary { background: #94A3B8; }
    .legend { font-size: 12px; color: var(--muted); margin-top: 10px; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Agro Grad-CAM — Diagnóstico Foliar</h1>
        <div class="subtitle">Envie a foto de uma folha de tomate para identificar a doença e ver onde o modelo olhou.</div>
      </div>
      <a class="api-link" href="/docs" target="_blank">Documentação Técnica (/docs) ↗</a>
    </header>

    <div id="drop-zone" class="upload-box">
      <div style="font-size: 15px; font-weight: 600;">Arraste a foto da folha aqui</div>
      <div style="font-size: 13px; color: var(--muted); margin-top: 4px;">Formatos aceitos: JPG, PNG, WEBP</div>
      <input id="file-input" type="file" accept="image/*" hidden />
      <button id="pick-btn" type="button" class="upload-btn">Escolher Imagem do Computador</button>
      <div id="status" class="status"></div>
    </div>

    <div id="results" class="results">
      <div class="card">
        <h2>1. Imagem Enviada</h2>
        <img id="orig-img" class="img-frame" alt="Imagem original da folha" />
      </div>

      <div class="card">
        <h2>2. Explicabilidade (Mapa Grad-CAM)</h2>
        <img id="cam-img" class="img-frame" alt="Mapa de calor Grad-CAM" />
        <div class="legend">Áreas em <strong>vermelho/amarelo</strong> indicam onde a rede neural focou para decidir.</div>
      </div>

      <div class="card" style="grid-column: 1 / -1;">
        <span class="diag-badge">Resultado da Análise</span>
        <div id="diag-title" class="diag-title">—</div>
        <div id="diag-conf" class="diag-conf">—</div>
        <div id="probs-list"></div>
      </div>
    </div>
  </div>

  <script>
    const LABELS_PT = {
      "Tomato___healthy": "Folha Saudável",
      "Tomato___Bacterial_spot": "Mancha Bacteriana (Bacterial spot)",
      "Tomato___Early_blight": "Pinta-Preta (Early blight)",
      "Tomato___Late_blight": "Requeima / Míldio (Late blight)",
      "Tomato___Septoria_leaf_spot": "Mancha de Septória (Septoria leaf spot)"
    };

    const dropZone = document.getElementById("drop-zone");
    const fileInput = document.getElementById("file-input");
    const pickBtn = document.getElementById("pick-btn");
    const statusEl = document.getElementById("status");
    const resultsEl = document.getElementById("results");

    pickBtn.addEventListener("click", (e) => { e.stopPropagation(); fileInput.click(); });
    dropZone.addEventListener("click", () => fileInput.click());
    dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("drag"); });
    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag"));
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropZone.classList.remove("drag");
      if (e.dataTransfer.files.length) analyzeFile(e.dataTransfer.files[0]);
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files.length) analyzeFile(fileInput.files[0]);
    });

    async function analyzeFile(file) {
      statusEl.className = "status";
      statusEl.textContent = "Analisando imagem e gerando mapa Grad-CAM...";
      document.getElementById("orig-img").src = URL.createObjectURL(file);

      const form = new FormData();
      form.append("file", file);

      try {
        const res = await fetch("/predict", { method: "POST", body: form });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Erro ao analisar imagem.");

        document.getElementById("cam-img").src = "data:image/png;base64," + data.gradcam_overlay_base64;
        document.getElementById("diag-title").textContent = LABELS_PT[data.predicted_class] || data.predicted_class;
        document.getElementById("diag-conf").textContent = `Confiança do modelo: ${(data.confidence * 100).toFixed(1)}% (${data.arch})`;

        const sorted = Object.entries(data.probabilities).sort((a, b) => b[1] - a[1]);
        document.getElementById("probs-list").innerHTML = sorted.map(([cls, p], idx) => `
          <div class="prob-row">
            <div class="prob-head">
              <span>${LABELS_PT[cls] || cls}</span>
              <strong>${(p * 100).toFixed(1)}%</strong>
            </div>
            <div class="bar-bg">
              <div class="bar-fill ${idx === 0 ? "" : "secondary"}" style="width: ${(p * 100).toFixed(1)}%"></div>
            </div>
          </div>
        `).join("");

        resultsEl.classList.add("visible");
        statusEl.textContent = "Análise concluída!";
      } catch (err) {
        statusEl.className = "status error";
        statusEl.textContent = err.message;
      }
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home() -> HTMLResponse:
    """Interface web amigável em português para upload e visualização do Grad-CAM."""
    return HTMLResponse(content=HOME_HTML)


@app.get("/health")
def healthcheck() -> Dict[str, object]:
    """Endpoint de verificação de saúde da API e status do modelo carregado."""
    try:
        bundle = get_model_bundle()
        return {
            "status": "ok",
            "model_loaded": True,
            "arch": bundle.arch,
            "device": str(bundle.device),
            "classes": bundle.class_names,
        }
    except FileNotFoundError:
        return {
            "status": "degraded",
            "model_loaded": False,
            "detail": f"Checkpoint não encontrado em {DEFAULT_MODEL_PATH}",
        }


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)) -> PredictionResponse:
    """Recebe uma imagem de folha e retorna classe predita, confiança e Grad-CAM em base64."""
    try:
        bundle = get_model_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Arquivo vazio.")

    input_tensor = _read_image_tensor(raw_bytes, bundle)
    pred_class, confidence, probs_dict, png_bytes = _run_inference_and_gradcam(
        bundle, input_tensor
    )
    overlay_b64 = base64.b64encode(png_bytes).decode("ascii")

    return PredictionResponse(
        predicted_class=pred_class,
        confidence=round(confidence, 6),
        probabilities=probs_dict,
        arch=bundle.arch,
        gradcam_overlay_base64=overlay_b64,
    )


@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)) -> Response:
    """Retorna diretamente a imagem PNG com o mapa Grad-CAM sobreposto."""
    try:
        bundle = get_model_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Arquivo vazio.")

    input_tensor = _read_image_tensor(raw_bytes, bundle)
    pred_class, confidence, _probs, png_bytes = _run_inference_and_gradcam(
        bundle, input_tensor
    )

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={
            "X-Predicted-Class": pred_class,
            "X-Confidence": f"{confidence:.4f}",
        },
    )
