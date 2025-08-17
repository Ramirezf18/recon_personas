# src/oop/cli.py
import argparse
from pathlib import Path
import csv
import json
import numpy as np

from .face_engine import AppConfig, Recognizer

def _collect_images(dir_path: Path):
    exts = {'.jpg','.jpeg','.png','.bmp','.webp'}
    return [p for p in dir_path.rglob('*') if p.suffix.lower() in exts]

def _sweep_threshold(pos_sims, neg_sims, start=0.30, end=0.60, step=0.01):
    best_t, best_f1 = start, -1.0
    ts = np.arange(start, end + 1e-9, step)
    out = []
    for t in ts:
        tp = float((pos_sims >= t).mean()) if len(pos_sims) else 0.0
        fp = float((neg_sims >= t).mean()) if len(neg_sims) else 0.0
        prec = tp / (tp + fp + 1e-9)
        rec  = tp
        f1 = 2*prec*rec/(prec+rec+1e-9)
        out.append({'threshold': float(t), 'TPR': tp, 'FPR': fp, 'precision': float(prec), 'recall': float(rec), 'F1': float(f1)})
        if f1 > best_f1:
            best_t, best_f1 = float(t), float(f1)
    return best_t, best_f1, out

def main():
    ap = argparse.ArgumentParser(prog="face-oop", description="Reconocimiento facial (OOP)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # enroll
    p_enroll = sub.add_parser("enroll", help="Construir facebank desde dataset_raw")
    p_enroll.add_argument("--data", type=str, required=True, help="Carpeta dataset_raw/<CODIGO>/*.jpg")
    p_enroll.add_argument("--out", type=str, default="data/facebank", help="Carpeta de salida")
    p_enroll.add_argument("--config", type=str, default="config/app.yaml", help="Config YAML")
    p_enroll.add_argument("--no-aug", action="store_true", help="Desactivar augmentations")

    # infer
    p_infer = sub.add_parser("infer", help="Inferencia con una imagen")
    p_infer.add_argument("--image", type=str, required=True, help="Ruta a imagen")
    p_infer.add_argument("--facebank", type=str, default="data/facebank/facebank.npz", help="NPZ del facebank")
    p_infer.add_argument("--config", type=str, default="config/app.yaml", help="Config YAML")
    p_infer.add_argument("--threshold", type=float, default=None, help="Umbral override")

    # update add
    p_add = sub.add_parser("update-add", help="Agregar identidad nueva sin reinscribir todo")
    p_add.add_argument("--code", type=str, required=True, help="Código/nombre de la nueva identidad")
    gsrc = p_add.add_mutually_exclusive_group(required=True)
    gsrc.add_argument("--dir", type=str, help="Carpeta con imágenes de la nueva identidad")
    gsrc.add_argument("--images", nargs="+", help="Lista de imágenes")
    p_add.add_argument("--facebank", type=str, default="data/facebank/facebank.npz")
    p_add.add_argument("--config", type=str, default="config/app.yaml")
    p_add.add_argument("--no-aug", action="store_true", help="Desactivar augmentations")

    # update merge
    p_merge = sub.add_parser("update-merge", help="Fusionar imagen(es) a una identidad existente")
    p_merge.add_argument("--code", type=str, required=True, help="Código existente")
    gsrcm = p_merge.add_mutually_exclusive_group(required=True)
    gsrcm.add_argument("--dir", type=str, help="Carpeta con imágenes para fusionar")
    gsrcm.add_argument("--images", nargs="+", help="Lista de imágenes")
    p_merge.add_argument("--facebank", type=str, default="data/facebank/facebank.npz")
    p_merge.add_argument("--config", type=str, default="config/app.yaml")
    p_merge.add_argument("--no-aug", action="store_true", help="Desactivar augmentations")

    # eval calibrate
    p_cal = sub.add_parser("eval-calibrate", help="Calcular umbral óptimo con un CSV (path,label)")
    p_cal.add_argument("--csv", type=str, required=True, help="CSV con columnas path,label")
    p_cal.add_argument("--facebank", type=str, default="data/facebank/facebank.npz")
    p_cal.add_argument("--config", type=str, default="config/app.yaml")
    p_cal.add_argument("--start", type=float, default=0.30)
    p_cal.add_argument("--end", type=float, default=0.60)
    p_cal.add_argument("--step", type=float, default=0.01)
    p_cal.add_argument("--out-json", type=str, default="outputs/reports/calibration.json", help="Ruta para guardar resultados")

    args = ap.parse_args()

    if args.cmd == "enroll":
        cfg = AppConfig.from_yaml(Path(args.config))
        rec = Recognizer(cfg)
        rec.enroll_dataset(Path(args.data), Path(args.out), use_aug=(not args.no_aug))
        print(f"Facebank creado en {args.out}")

    elif args.cmd == "infer":
        cfg = AppConfig.from_yaml(Path(args.config))
        rec = Recognizer(cfg)
        rec.load_bank(Path(args.facebank))
        res = rec.infer_path(Path(args.image), threshold=args.threshold)
        print(res)

    elif args.cmd == "update-add":
        cfg = AppConfig.from_yaml(Path(args.config))
        rec = Recognizer(cfg)
        fb = Path(args.facebank)
        rec.load_bank(fb)
        if args.dir:
            imgs = _collect_images(Path(args.dir))
        else:
            imgs = [Path(p) for p in args.images]
        rec.add_identity(args.code, imgs, use_aug=(not args.no_aug))
        rec.save_bank(fb, fb.with_name("meta.json"))
        print(f"Agregada identidad '{args.code}' y guardado en {fb}")

    elif args.cmd == "update-merge":
        cfg = AppConfig.from_yaml(Path(args.config))
        rec = Recognizer(cfg)
        fb = Path(args.facebank)
        rec.load_bank(fb)
        if args.dir:
            imgs = _collect_images(Path(args.dir))
        else:
            imgs = [Path(p) for p in args.images]
        rec.merge_identity(args.code, imgs, use_aug=(not args.no_aug))
        rec.save_bank(fb, fb.with_name("meta.json"))
        print(f"Fusionadas nuevas imágenes en identidad '{args.code}' en {fb}")

    elif args.cmd == "eval-calibrate":
        cfg = AppConfig.from_yaml(Path(args.config))
        rec = Recognizer(cfg)
        rec.load_bank(Path(args.facebank))

        # leer CSV
        rows = []
        with open(args.csv, "r", encoding="utf-8") as f:
            r = csv.DictReader(f)
            for row in r:
                if "path" in row and "label" in row:
                    rows.append({"path": row["path"], "label": row["label"]})

        pos_sims = []
        neg_sims = []

        # Para cada muestra:
        # - Si label coincide con una identidad del bank => positivo: similitud con su plantilla real
        # - Si label == "unknown" o no existe en bank => negativo: max similitud contra cualquier plantilla
        labels = rec.bank.label_names  # type: ignore
        bank_templates = rec.bank.templates  # type: ignore

        for row in rows:
            p = Path(row["path"])
            label = row["label"]
            # embed consulta con TTA flip como en inferencia
            img = cv2.imread(str(p))
            emb, det = rec.embedder.embed_array(img)
            if emb is None:
                continue
            if cfg.tta_flip:
                imgf = cv2.flip(img, 1)
                embf, _ = rec.embedder.embed_array(imgf)
                if embf is not None:
                    emb = emb + embf
                    emb = emb / (np.linalg.norm(emb) + 1e-12)
            sims = bank_templates @ emb
            if label in labels:
                idx = labels.index(label)
                pos_sims.append(float(sims[idx]))
            else:
                neg_sims.append(float(np.max(sims)))

        pos_sims = np.array(pos_sims, dtype=np.float32)
        neg_sims = np.array(neg_sims, dtype=np.float32)
        best_t, best_f1, curve = _sweep_threshold(pos_sims, neg_sims, args.start, args.end, args.step)

        result = {
            "best_threshold": round(float(best_t), 3),
            "best_F1": float(best_f1),
            "num_pos": int(pos_sims.size),
            "num_neg": int(neg_sims.size),
            "curve": curve,
        }
        outp = Path(args.out_json)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
