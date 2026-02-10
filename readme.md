# alu-check

## Como rodar

1. Garanta que o Python 3.10+ está instalado.
2. Crie e ative um ambiente virtual:
   - PowerShell: `python -m venv .venv` e depois `.\.venv\Scripts\Activate.ps1`
   - (Opcional) Bash: `python -m venv .venv` e depois `source .venv/bin/activate`
3. Instale as dependências: `pip install -r requirements.txt`
4. Execute o app.py já com a venv ativa.


# Pipeline de treino (SKU-110K -> StarScan)

Instruções para treinar o detector em duas etapas: pré-treino no SKU-110K local e fine-tuning no dataset StarScan.

## Pré-requisitos
- Python 3.10+ (use o ambiente `.venv`)
- Ultralytics YOLO 11 instalado no venv (`pip install ultralytics`)
- Dados já convertidos:
  - SKU-110K em `treino/new_strategy/SKU110K_fixed` com `train.txt`, `val.txt`, `test.txt` e `labels/`.
  - StarScan30 em `treino/new_strategy/StarScan30` com `train/`, `valid/`, `test/`.
  - Arquivos YAML:
    - SKU: `treino/new_strategy/sku-110k.yaml`
    - StarScan: `treino/new_strategy/StarScan30/data.yaml`

## 1) Pré-treino no SKU-110K (class-agnostic, 1 classe)
Exemplo usando YOLO11m:
```
python -m ultralytics \
  detect train \
  data=treino/new_strategy/sku-110k.yaml \
  model=treino/new_strategy/yolo11m.pt \
  epochs=20 imgsz=640 batch=4 device=0 \
  project=treino/runs name=yolo_sku110k_ft
```
Ajuste `batch` conforme VRAM.  
Saída: `treino/runs/yolo_sku110k_ft/weights/best.pt` (checkpoint base para FT).

## 2) Fine-tuning no StarScan (multi-classe)
Use o checkpoint do passo 1:
```
python -m ultralytics \
  detect train \
  data=treino/new_strategy/StarScan30/data.yaml \
  model=treino/runs/yolo_sku110k_ft/weights/best.pt \
  epochs=60 imgsz=800 batch=4 device=0 \
  lr0=0.002 close_mosaic=10 patience=15 \
  project=treino/runs name=sku_ft_starscan_m
```
Recomendações:
`imgsz` 800 ajuda em peças pequenas/coladas; reduza se faltar VRAM.
`close_mosaic=10` desliga mosaic no fim para refinar boxes.
Early stopping (`patience`) evita overfit (modelo ficar viciado apenas nas imagens do dataset).

## 3) Avaliação rápida
```
yolo detect val \
  data=treino/new_strategy/StarScan30/data.yaml \
  model=treino/runs/sku_ft_starscan_m/weights/best.pt \
  device=0
```

## 4) Continuação de treino (opcional)
Para mais épocas a partir do melhor checkpoint:
```
yolo detect train \
  data=treino/new_strategy/StarScan30/data.yaml \
  model=treino/runs/sku_ft_starscan_m/weights/best.pt \
  epochs=40 imgsz=800 batch=4 lr0=0.0015 close_mosaic=10 patience=12 \
  project=treino/runs name=sku_ft_starscan_m_ft2
```

## Notas úteis
- Se faltar VRAM: reduza `imgsz` ou `batch`; `--cache` pode acelerar mas consome RAM.
- Caminhos absolutos no YAML evitam que o YOLO tente baixar datasets.
- Mantenha `best.pt` separado de `last.pt`; use o `best.pt` para validar e inferir.
