# Reconocimiento por Facebank (1 foto por persona)

Este proyecto implementa un flujo simple para reconocer personas usando **embeddings ArcFace (InsightFace)**.
- **Inscripción**: construir un *facebank* (plantilla por código) desde `data/dataset_raw/<CODIGO>/*.jpg`.
- **Inferencia**: dado `data/samples/*.jpg`, predecir el **código** más similar o **"desconocido"** por umbral.

## Pasos rápidos
```bash
python -m venv .venv
# Activar venv (Windows PowerShell): .\.venv\Scripts\Activate.ps1
# Activar venv (Linux/Mac): source .venv/bin/activate
pip install -r requirements.txt

# (opcional) Aumentos con 1 foto por persona
python src/augment_one.py

# Construir facebank
python src/facebank_insightface.py --data data/dataset_raw --out data/facebank

# Inferencia
python src/facebank_insightface.py --out data/facebank --infer data/samples/prueba.png
```

Consulta `config/app.yaml` para cambiar modelo, umbral y providers.
