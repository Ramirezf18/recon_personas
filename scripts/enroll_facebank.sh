#!/usr/bin/env bash
set -e
python src/facebank_insightface.py --data data/dataset_raw --out data/facebank --config config/app.yaml
