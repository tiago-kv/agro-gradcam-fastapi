# Agro Grad-CAM — Diagnóstico Fitossanitário Explicável + API FastAPI/Docker

Classificador de doenças foliares baseado em Transfer Learning (`ResNet18` / `EfficientNet-B0`) com explicabilidade visual via **Grad-CAM** puro em PyTorch e **serving em produção via FastAPI + Docker**, voltado para **Agricultura de Precisão**.

> **Conexão com Monitoramento Climático-Agrícola:** Este módulo de visão computacional compõe a frente de diagnóstico em campo de uma arquitetura maior de AgTech — preparando a base para integração futura com séries climáticas e produtividade agrícola em pipeline cloud.

---

## Resultados Obtidos (PlantVillage — Tomate, 5 Classes)

* **Dataset:** `8.398` imagens reais (`Tomato___Bacterial_spot`, `Tomato___Early_blight`, `Tomato___healthy`, `Tomato___Late_blight`, `Tomato___Septoria_leaf_spot`), split estratificado `70/15/15` sem *data leakage*.
* **Conjunto de Teste (`N = 1.260`):**
  * **Accuracy:** `90,32%`
  * **Macro F1-score:** `89,20%` (`0.8920`)
  * **F1 por classe:** `healthy (0,98)` · `Bacterial_spot (0,93)` · `Late_blight (0,91)` · `Septoria_leaf_spot (0,88)` · `Early_blight (0,76)`
* **Evidências Visuais:**

### Interface Web em Produção (`GET /` — FastAPI)
![Interface Web Agro Grad-CAM em funcionamento](outputs/app_demo.png)

### Exemplos nas 5 Classes de Tomate (Foto Original + Grad-CAM)
![Exemplos das 5 classes de tomate com Grad-CAM](outputs/tomato_examples_grid.png)

### Explicabilidade Grad-CAM no Conjunto de Teste (Acertos e Erros)
![Grade Grad-CAM no conjunto de teste](outputs/gradcam_grid.png)

### Matriz de Confusão no Conjunto de Teste (`N = 1.260`)
![Matriz de confusão no conjunto de teste](outputs/test_confusion_matrix.png)

---

## Arquitetura do Projeto

```text
01-agro-gradcam/
├── .github/workflows/ci.yml      # CI automático (pytest + smoke_test)
├── data/                         # Dataset PlantVillage (subpastas por classe)
├── models/                       # Checkpoints treinados (best_model.pth)
├── notebooks/
│   └── 01_eda_e_baseline.ipynb   # Análise exploratória e visualização inicial
├── outputs/                      # Matrizes de confusão e grade Grad-CAM
├── src/
│   ├── api.py                    # API REST FastAPI (/health, /predict, /predict/image)
│   ├── dataset.py                # Split estratificado anti-leakage + DataLoaders
│   ├── model.py                  # ResNet18 / EfficientNet-B0 + seleção de device
│   ├── gradcam.py                # Grad-CAM puro com hooks e limpeza automática
│   ├── train.py                  # Treinamento CLI com early stopping (seed=42)
│   ├── evaluate.py               # Avaliação em teste + outputs/gradcam_grid.png
│   └── smoke_test.py             # Teste ponta a ponta com imagens sintéticas
├── tests/
│   └── test_api.py               # Testes de contrato da API e limpeza de hooks
├── DECISOES.md                   # Decisões técnicas e arquiteturais
├── Dockerfile                    # Imagem Python 3.11-slim com HEALTHCHECK
└── requirements.txt
```

---

## Como Executar

### 1. Testes Automatizados e Smoke Test
```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
pytest -v
python src/smoke_test.py
```

### 2. Treinamento e Avaliação (Dataset Real)
```powershell
python src/train.py --data-dir data/plantvillage --arch resnet18 --epochs 6 --batch-size 32 --lr 0.001 --freeze-backbone
python src/evaluate.py --data-dir data/plantvillage --arch resnet18 --batch-size 32
```

### 3. API REST em Produção (FastAPI + Swagger `/docs`)
```powershell
uvicorn src.api:app --host 0.0.0.0 --port 8000
# Acesse http://localhost:8000/docs para testar upload de folhas no navegador
```

### 4. Container Docker
```powershell
docker build -t agro-gradcam-api .
docker run -p 8000:8000 agro-gradcam-api
```
