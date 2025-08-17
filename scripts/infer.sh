#!/usr/bin/env bash
set -e
python src/facebank_insightface.py --out data/facebank --config config/app.yaml --infer "$1"
