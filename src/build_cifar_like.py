#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# build_cifar_like.py — Construye un dataset "tipo CIFAR-100" a partir de imágenes sueltas.
# - Genera dos salidas opcionales:
#   1) Carpeta estilo ImageFolder (train/val/test/<fine_class>/img.png)
#   2) Pickles "cifar-like" con 'data' (N x 3*size*size), 'fine_labels', 'coarse_labels', 'filenames'
# - Acepta estructura de entrada:
#     A) input_dir/<coarse>/<fine>/*.jpg|png|...  (dos niveles)
#     B) input_dir/<fine>/*.jpg|png|...           (un nivel) + --coarse-map que mapea fine->coarse
# - Redimensiona a --size (por defecto 32). Por defecto usa 'fit+pad' (letterbox). Opcionalmente 'stretch' o 'center-crop'.
# - Hace splits estratificados por 'fine' (train/val/test).
# Uso:
#     python build_cifar_like.py --input /ruta/imagenes --out ./cifar_out --size 32 --val 0.1 --test 0.1 --format both
#     # Si estructura un-nivel:
#     python build_cifar_like.py --input imgs_fine_only --coarse-map fine_to_coarse.yaml
#
# Requerimientos: pillow, numpy, scikit-learn, tqdm, pyyaml

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm

try:
    import yaml  # type: ignore
except Exception:
    yaml = None

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(root: Path) -> List[Path]:
    return [p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS]


def detect_structure(input_dir: Path) -> int:
    '''
    Retorna 2 si detecta <coarse>/<fine>/img, 1 si detecta <fine>/img.
    Lanza error si no puede inferir.
    '''
    imgs = list_images(input_dir)
    if not imgs:
        raise ValueError(f"No se encontraron imágenes en {input_dir}")
    depths = []
    for p in imgs[:200]:
        rel = p.relative_to(input_dir)
        depths.append(len(rel.parts))
    two_level = sum(1 for d in depths if d >= 3)
    one_level = sum(1 for d in depths if d == 2)
    if two_level > one_level:
        return 2
    elif one_level >= two_level:
        return 1
    raise ValueError("Estructura no reconocida. Use carpetas <coarse>/<fine>/img o <fine>/img.")


def build_samples(input_dir: Path, structure: int, coarse_map: Optional[Dict[str, str]] = None) -> List[Dict]:
    samples = []
    imgs = list_images(input_dir)
    for p in imgs:
        rel = p.relative_to(input_dir)
        parts = rel.parts
        if structure == 2:
            coarse, fine = parts[0], parts[1]
        else:
            fine = parts[0]
            if coarse_map:
                coarse = coarse_map.get(fine, "none")
            else:
                coarse = "none"
        samples.append({"path": p, "fine": fine, "coarse": coarse})
    return samples


def build_label_maps(samples: List[Dict]) -> Tuple[Dict[str, int], Dict[str, int]]:
    fine_names = sorted({s["fine"] for s in samples})
    coarse_names = sorted({s["coarse"] for s in samples})
    fine2id = {n: i for i, n in enumerate(fine_names)}
    coarse2id = {n: i for i, n in enumerate(coarse_names)}
    return fine2id, coarse2id


def stratified_split(samples: List[Dict], val_ratio: float, test_ratio: float, seed: int = 42):
    y = np.array([s["fine"] for s in samples])
    idx = np.arange(len(samples))

    sss_test = StratifiedShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
    train_val_idx, test_idx = next(sss_test.split(idx, y))

    y_tv = y[train_val_idx]
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio / (1 - test_ratio), random_state=seed)
    train_idx, val_idx = next(sss_val.split(train_val_idx, y_tv))

    train_idx = train_val_idx[train_idx]
    val_idx = train_val_idx[val_idx]

    splits = {"train": train_idx.tolist(), "val": val_idx.tolist(), "test": test_idx.tolist()}
    return splits


def resize_image(im: Image.Image, size: int, mode: str = "fit") -> Image.Image:
    '''
    mode:
      - 'fit': letterbox con relleno negro para mantener aspecto
      - 'stretch': estira a (size,size)
      - 'crop': center-crop luego resize (recorte cuadrado del lado menor)
    '''
    im = im.convert("RGB")
    if mode == "stretch":
        return im.resize((size, size), Image.BICUBIC)
    if mode == "crop":
        w, h = im.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        im = im.crop((left, top, left + side, top + side))
        return im.resize((size, size), Image.BICUBIC)
    im_thumb = ImageOps.contain(im, (size, size), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    x = (size - im_thumb.size[0]) // 2
    y = (size - im_thumb.size[1]) // 2
    canvas.paste(im_thumb, (x, y))
    return canvas


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def save_imagefolder(samples: List[Dict],
                     splits: Dict[str, List[int]],
                     fine2id: Dict[str, int],
                     out_dir: Path,
                     size: int,
                     resize_mode: str):
    base = out_dir / "imagefolder"
    for split, indices in splits.items():
        for i in tqdm(indices, desc=f"ImageFolder {split}"):
            s = samples[i]
            fine = s["fine"]
            dst_dir = base / split / fine
            ensure_dir(dst_dir)
            try:
                im = Image.open(s["path"])
                im = resize_image(im, size, resize_mode)
                dst = dst_dir / f"{s['path'].stem}.png"
                ctr = 1
                while dst.exists():
                    dst = dst_dir / f"{s['path'].stem}_{ctr}.png"
                    ctr += 1
                im.save(dst, format="PNG", compress_level=3)
            except Exception as e:
                print(f"[WARN] No se pudo procesar {s['path']}: {e}")
    meta = {
        "size": size,
        "fine_classes": sorted(fine2id.keys()),
    }
    (base / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def pil_to_cifar_row(im: Image.Image, size: int) -> np.ndarray:
    arr = np.asarray(im, dtype=np.uint8)  # (H,W,3)
    if arr.shape[0] != size or arr.shape[1] != size:
        raise ValueError("Tamaño inesperado de imagen al serializar CIFAR.")
    r = arr[:, :, 0].reshape(-1)
    g = arr[:, :, 1].reshape(-1)
    b = arr[:, :, 2].reshape(-1)
    return np.concatenate([r, g, b], axis=0)


def save_cifar_pickles(samples: List[Dict],
                       splits: Dict[str, List[int]],
                       fine2id: Dict[str, int],
                       coarse2id: Dict[str, int],
                       out_dir: Path,
                       size: int,
                       resize_mode: str):
    base = out_dir / "cifar_like"
    ensure_dir(base)
    meta = {
        "size": size,
        "fine_label_names": [k for k, _ in sorted(fine2id.items(), key=lambda kv: kv[1])],
        "coarse_label_names": [k for k, _ in sorted(coarse2id.items(), key=lambda kv: kv[1])],
        "fine_to_coarse": {str(fine2id[f]): int(coarse2id[
            next(s['coarse'] for s in samples if s['fine'] == f)
        ]) for f in fine2id.keys()}
    }
    (base / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    for split, indices in splits.items():
        data = []
        fine_labels = []
        coarse_labels = []
        filenames = []
        for i in tqdm(indices, desc=f"Pickle {split}"):
            s = samples[i]
            try:
                im = Image.open(s["path"])
                im = resize_image(im, size, resize_mode)
                row = pil_to_cifar_row(im, size)
                data.append(row)
                fine_labels.append(fine2id[s["fine"]])
                coarse_labels.append(coarse2id[s["coarse"]])
                filenames.append(s["path"].name)
            except Exception as e:
                print(f"[WARN] No se pudo procesar {s['path']}: {e}")
        if not data:
            print(f"[WARN] Split {split} quedó vacío.")
            continue
        batch = {
            "batch_label": f"{split}",
            "data": np.vstack(data).astype(np.uint8),
            "fine_labels": np.array(fine_labels, dtype=np.int64),
            "coarse_labels": np.array(coarse_labels, dtype=np.int64),
            "filenames": filenames,
        }
        np.savez_compressed(base / f"{split}.npz", **batch)


def compute_mean_std_imagefolder(folder_split_dir: Path):
    '''Calcula mean/std por canal en [0,1] sobre un split de ImageFolder (e.g., imagefolder/train).'''
    import numpy as np
    pixels_sum = np.zeros(3, dtype=np.float64)
    pixels_sq_sum = np.zeros(3, dtype=np.float64)
    n_pixels = 0
    imgs = list([p for p in folder_split_dir.rglob("*.png")])
    for p in tqdm(imgs, desc=f"Stats {folder_split_dir.name}"):
        im = Image.open(p).convert("RGB")
        arr = (np.asarray(im, dtype=np.float32) / 255.0)  # HWC
        h, w, _ = arr.shape
        n = h * w
        pixels_sum += arr.reshape(-1, 3).sum(axis=0)
        pixels_sq_sum += (arr.reshape(-1, 3) ** 2).sum(axis=0)
        n_pixels += n
    mean = (pixels_sum / n_pixels).tolist()
    var = (pixels_sq_sum / n_pixels - np.array(mean) ** 2).tolist()
    std = list(np.sqrt(np.maximum(var, 1e-12)))
    return mean, std


def main():
    ap = argparse.ArgumentParser(description="Construye dataset tipo CIFAR-100 desde imágenes.")
    ap.add_argument("--input", required=True, type=str, help="Carpeta raíz de entrada con imágenes.")
    ap.add_argument("--out", type=str, default="./cifar_out", help="Carpeta de salida.")
    ap.add_argument("--size", type=int, default=32, help="Tamaño de lado (CIFAR=32).")
    ap.add_argument("--val", type=float, default=0.1, dest="val_ratio", help="Proporción para validación.")
    ap.add_argument("--test", type=float, default=0.1, dest="test_ratio", help="Proporción para test.")
    ap.add_argument("--format", type=str, default="both", choices=["both", "imagefolder", "pickle"], help="Formato de salida.")
    ap.add_argument("--resize", type=str, default="fit", choices=["fit", "stretch", "crop"], help="Estrategia de redimensionado.")
    ap.add_argument("--coarse-map", type=str, default=None, help="YAML/CSV con mapeo fine->coarse si estructura un-nivel.")
    ap.add_argument("--seed", type=int, default=42, help="Semilla para splits estratificados.")
    args = ap.parse_args()

    input_dir = Path(args.input).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    ensure_dir(out_dir)

    coarse_map = None
    if args.coarse_map:
        p = Path(args.coarse_map)
        if not p.exists():
            raise FileNotFoundError(f"No existe {p}")
        if p.suffix.lower() in {".yaml", ".yml"}:
            if yaml is None:
                raise ImportError("pyyaml no instalado. Instálelo o use CSV.")
            obj = yaml.safe_load(p.read_text(encoding="utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("YAML inválido: se espera dict fine->coarse")
            coarse_map = {str(k): str(v) for k, v in obj.items()}
        else:
            rows = [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
            coarse_map = {}
            for line in rows:
                if "," in line:
                    fine, coarse = line.split(",", 1)
                    coarse_map[fine.strip()] = coarse.strip()

    structure = detect_structure(input_dir)
    samples = build_samples(input_dir, structure, coarse_map)
    if len({s['fine'] for s in samples}) < 2:
        raise ValueError("Se requieren al menos 2 clases 'fine' para split estratificado.")

    splits = stratified_split(samples, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=args.seed)
    fine2id, coarse2id = build_label_maps(samples)

    if args.format in ("both", "imagefolder"):
        save_imagefolder(samples, splits, fine2id, out_dir, size=args.size, resize_mode=args.resize)
        train_dir = out_dir / "imagefolder" / "train"
        if train_dir.exists():
            mean, std = compute_mean_std_imagefolder(train_dir)
            stats = {"train_mean": mean, "train_std": std}
            (out_dir / "imagefolder" / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    if args.format in ("both", "pickle"):
        save_cifar_pickles(samples, splits, fine2id, coarse2id, out_dir, size=args.size, resize_mode=args.resize)

    meta = {
        "size": args.size,
        "fine2id": fine2id,
        "coarse2id": coarse2id,
        "splits_count": {k: len(v) for k, v in splits.items()},
        "structure": "coarse/fine/img" if structure == 2 else "fine/img",
        "resize": args.resize,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Listo. Salida en", str(out_dir))


if __name__ == "__main__":
    main()
