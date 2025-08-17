import argparse
import json
from pathlib import Path
from typing import List
import numpy as np
import cv2
import yaml
from insightface.app import FaceAnalysis

def load_app(model: str, providers: List[str], det_size=(640,640)):
    app = FaceAnalysis(name=model, providers=providers or ['CPUExecutionProvider'])
    app.prepare(ctx_id=0, det_size=tuple(det_size))
    return app

def iter_images(root: Path):
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    return [p for p in root.rglob('*') if p.suffix.lower() in exts]

def build_facebank(data_dir: Path, out_dir: Path, model: str, providers: List[str], min_score: float, det_size):
    out_dir.mkdir(parents=True, exist_ok=True)
    app = load_app(model, providers, det_size)
    codes = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
    label_names, templates, counts = [], [], []
    for code in codes:
        paths = iter_images(data_dir / code)
        if not paths: 
            continue
        embs = []
        for p in paths:
            img = cv2.imread(str(p))
            if img is None:
                continue
            faces = app.get(img)
            if not faces: 
                continue
            face = max(faces, key=lambda f: float(f.det_score))
            if float(face.det_score) < min_score:
                continue
            embs.append(face.normed_embedding)
        if embs:
            E = np.stack(embs, 0)
            m = E.mean(0)
            m = m / np.linalg.norm(m)
            templates.append(m.astype(np.float32))
            label_names.append(code)
            counts.append(len(embs))
    if not templates:
        raise RuntimeError('No se generaron embeddings; verifica datos/modelo.')
    templates = np.stack(templates, 0)
    labels = np.arange(len(label_names), dtype=np.int64)
    np.savez(out_dir / 'facebank.npz', templates=templates, labels=labels, label_names=np.array(label_names, dtype=object))
    meta = {'model': model, 'providers': providers, 'min_score': min_score, 'det_size': det_size,
            'num_identities': int(templates.shape[0]), 'counts_per_identity': counts}
    (out_dir / 'meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f'Facebank con {templates.shape[0]} identidades guardado en {out_dir}')

def infer_one(image_path: Path, facebank_path: Path, model: str, providers: List[str], min_score: float, det_size, threshold: float, tta_flip=True):
    app = load_app(model, providers, det_size)
    bank = np.load(facebank_path, allow_pickle=True)
    templates = bank['templates']
    label_names = bank['label_names']

    img = cv2.imread(str(image_path))
    if img is None:
        return None
    faces = app.get(img)
    if not faces: 
        return None
    face = max(faces, key=lambda f: float(f.det_score))
    if float(face.det_score) < min_score:
        return None
    q = face.normed_embedding
    if tta_flip:
        imgf = cv2.flip(img, 1)
        faces_f = app.get(imgf)
        if faces_f:
            qf = max(faces_f, key=lambda f: float(f.det_score)).normed_embedding
            q = q + qf
            q = q / np.linalg.norm(q)
    sims = templates @ q
    i = int(np.argmax(sims))
    sim = float(sims[i])
    pred = str(label_names[i])
    if sim < threshold:
        pred = 'desconocido'
    return {'pred': pred, 'similarity': sim}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=str, help='data/dataset_raw')
    ap.add_argument('--out', type=str, default='data/facebank')
    ap.add_argument('--infer', type=str, default=None, help='ruta a imagen para prueba')
    ap.add_argument('--config', type=str, default='config/app.yaml')
    ap.add_argument('--model', type=str, default=None)
    ap.add_argument('--threshold', type=float, default=None)
    args = ap.parse_args()

    cfg = {}
    if Path(args.config).exists():
        with open(args.config, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f) or {}
    model = args.model or cfg.get('model', 'buffalo_l')
    providers = cfg.get('providers', ['CPUExecutionProvider'])
    min_score = float(cfg.get('min_score', 0.30))
    threshold = float(args.threshold if args.threshold is not None else cfg.get('threshold', 0.45))
    det_size = cfg.get('det_size', [640,640])
    tta_flip = bool(cfg.get('tta_flip', True))

    if args.data:
        build_facebank(Path(args.data), Path(args.out), model, providers, min_score, det_size)
    if args.infer:
        res = infer_one(Path(args.infer), Path(args.out) / 'facebank.npz', model, providers, min_score, det_size, threshold, tta_flip)
        print(res)

if __name__ == '__main__':
    main()
