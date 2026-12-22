# Decisões Técnicas e Arquiteturais (`01-agro-gradcam`)

## 1. Escolha do Escopo e Prevenção de *Shortcut Learning*
- **Decisão:** Treinar inicialmente em uma única cultura com 5 classes bem definidas do PlantVillage (`Tomato___Bacterial_spot`, `Tomato___Early_blight`, `Tomato___healthy`, `Tomato___Late_blight`, `Tomato___Septoria_leaf_spot`), em vez de misturar imagens de laboratório (*PlantVillage*) com imagens de campo (*PlantDoc*) no treino.
- **Justificativa:** Misturar domínios com fundos e iluminações distintas no treino induz a rede neural a aprender atalhos espúrios (ex.: cor do fundo) em vez dos sintomas foliares. Um segundo domínio deve ser usado apenas como avaliação externa (*domain shift*).

## 2. Prevenção Rigorosa de *Data Leakage*
- **Decisão:** O split estratificado (`70%` treino / `15%` validação / `15%` teste) é executado sobre a lista de caminhos de arquivo antes da criação dos objetos `Dataset`.
- **Justificativa:** Garante que nenhuma imagem aumentada do conjunto de treino vaze para validação ou teste. Apenas o `DataLoader` de treino aplica *data augmentation* (`RandomResizedCrop`, flips, rotação e `ColorJitter`).

## 3. Transfer Learning com Congelamento Inicial do Backbone
- **Decisão:** Uso de `ResNet18` pré-treinada na ImageNet com suporte a `--freeze-backbone`, otimizador `AdamW` e *early stopping* monitorando `Macro F1-score` na validação.
- **Justificativa:** Em cenários com desbalanceamento moderado (ex.: `Early_blight` com 1.000 imagens vs `Bacterial_spot` com 2.127), o *Macro F1* penaliza erros nas classes menores melhor do que a acurácia pura.

## 4. Grad-CAM Puro em PyTorch com Limpeza Segura de Hooks
- **Decisão:** Implementação direta em PyTorch com `register_forward_hook` e `register_full_backward_hook` encapsulados em um *context manager* (`__enter__`/`__exit__`).
- **Justificativa:** Garante que `.remove()` seja sempre chamado após a inferência, evitando vazamento de memória em execuções repetidas dentro da API FastAPI.

## 5. Serving em Produção (FastAPI + Docker)
- **Decisão:** Expor `/health`, `/predict` (JSON + imagem Grad-CAM em base64) e `/predict/image` (PNG direto) em FastAPI, empacotados em `Dockerfile` baseado em `python:3.11-slim` com `HEALTHCHECK`.
- **Justificativa:** Permite integrar o modelo tanto em dashboards/aplicações web quanto em sistemas externos via REST, com testes de contrato em `pytest` independentes de GPU ou pesos em disco.
