param([string]$img) 
python src/facebank_insightface.py --out data/facebank --config config/app.yaml --infer $img