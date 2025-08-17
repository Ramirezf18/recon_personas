# src/oop/face_engine.py
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional, Iterable, Dict, Sequence

import numpy as np
import cv2
import yaml

from insightface.app import FaceAnalysis


# -----------------------------
# Config
# -----------------------------
@dataclass
class AppConfig:
    model: str = "buffalo_l"
    providers: List[str] = None
    min_score: float = 0.30
    threshold: float = 0.45
    det_size: Tuple[int, int] = (640, 640)
    tta_flip: bool = True

    @staticmethod
    def from_yaml(path: Path) -> "AppConfig":
        obj = {}
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                obj = yaml.safe_load(f) or {}
        return AppConfig(
            model=obj.get("model", "buffalo_l"),
            providers=obj.get("providers", ["CPUExecutionProvider"]),
            min_score=float(obj.get("min_score", 0.30)),
            threshold=float(obj.get("threshold", 0.45)),
            det_size=tuple(obj.get("det_size", [640, 640])),
            tta_flip=bool(obj.get("tta_flip", True)),
        )


# -----------------------------
# Face embedder (model wrapper)
# -----------------------------
class FaceEmbedder:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.app = FaceAnalysis(name=cfg.model, providers=cfg.providers or ["CPUExecutionProvider"])
        self.app.prepare(ctx_id=0, det_size=cfg.det_size)

    def embed_array(self, img_bgr: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
        # Returns (embedding, det_score). Emb is L2-normalized vector or None if no face.
        if img_bgr is None:
            return None, 0.0
        faces = self.app.get(img_bgr)
        if not faces:
            return None, 0.0
        face = max(faces, key=lambda f: float(f.det_score))
        if float(face.det_score) < self.cfg.min_score:
            return None, float(face.det_score)
        return face.normed_embedding, float(face.det_score)

    def embed_path(self, img_path: Path) -> Tuple[Optional[np.ndarray], float]:
        img = cv2.imread(str(img_path))
        return self.embed_array(img)


# -----------------------------
# Data augmentation (for 1-shot)
# -----------------------------
class Augmenter:
    def __init__(self, enable: bool = True):
        self.enable = enable

    def augment(self, img_bgr: np.ndarray) -> List[np.ndarray]:
        if not self.enable or img_bgr is None:
            return [img_bgr]
        h, w = img_bgr.shape[:2]
        out = [img_bgr]
        # flip
        out.append(cv2.flip(img_bgr, 1))
        # brightness/contrast
        for a in [0.9, 1.1]:
            out.append(cv2.convertScaleAbs(img_bgr, alpha=a, beta=0))
        # blur
        out.append(cv2.GaussianBlur(img_bgr, (3,3), 0.8))
        # small rotations
        for ang in [-8, -4, 4, 8]:
            M = cv2.getRotationMatrix2D((w/2, h/2), ang, 1.0)
            out.append(cv2.warpAffine(img_bgr, M, (w, h), borderMode=cv2.BORDER_REPLICATE))
        return out


# -----------------------------
# FaceBank: templates and labels
# -----------------------------
class FaceBank:
    def __init__(self):
        self.templates: Optional[np.ndarray] = None  # (M, D)
        self.label_names: List[str] = []            # length M
        self.counts: Optional[np.ndarray] = None    # (M,), #embeddings usados por identidad

    @staticmethod
    def iter_images(root: Path) -> Iterable[Path]:
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        for p in root.rglob("*"):
            if p.suffix.lower() in exts:
                yield p

    @staticmethod
    def _normalize(v: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(v)
        if n <= 1e-12:
            return v
        return v / n

    def enroll_from_dir(self, dataset_root: Path, embedder: FaceEmbedder, augmenter: Optional[Augmenter] = None) -> None:
        codes = sorted([d.name for d in dataset_root.iterdir() if d.is_dir()])
        templates: List[np.ndarray] = []
        names: List[str] = []
        counts: List[int] = []

        for code in codes:
            paths = list(self.iter_images(dataset_root / code))
            if not paths:
                continue
            embs: List[np.ndarray] = []
            for p in paths:
                img = cv2.imread(str(p))
                imgs = (augmenter.augment(img) if augmenter else [img])
                for im in imgs:
                    emb, det = embedder.embed_array(im)
                    if emb is not None:
                        embs.append(emb)
            if embs:
                E = np.stack(embs, axis=0)
                m = E.mean(axis=0)
                m = self._normalize(m)
                templates.append(m.astype(np.float32))
                names.append(code)
                counts.append(len(embs))

        if not templates:
            raise RuntimeError("No se generaron plantillas; verifica dataset y parámetros.")
        self.templates = np.stack(templates, axis=0)
        self.label_names = names
        self.counts = np.array(counts, dtype=np.int64)

    def _index_of(self, code: str) -> int:
        try:
            return self.label_names.index(code)
        except ValueError:
            return -1

    def add_identity(self, code: str, image_paths: Sequence[Path], embedder: FaceEmbedder, augmenter: Optional[Augmenter] = None) -> None:
        if self.templates is None:
            raise RuntimeError("FaceBank vacío; carga o inscribe primero.")
        if self._index_of(code) != -1:
            raise ValueError(f"La identidad '{code}' ya existe. Usa 'merge' si deseas fusionar.")

        embs: List[np.ndarray] = []
        for p in image_paths:
            img = cv2.imread(str(p))
            if img is None:
                continue
            imgs = (augmenter.augment(img) if augmenter else [img])
            for im in imgs:
                emb, det = embedder.embed_array(im)
                if emb is not None:
                    embs.append(emb)
        if not embs:
            raise RuntimeError("No se obtuvieron embeddings para la nueva identidad.")
        E = np.stack(embs, axis=0)
        m = self._normalize(E.mean(axis=0)).astype(np.float32)
        # Append
        self.templates = np.vstack([self.templates, m[None, :]])
        self.label_names.append(code)
        if self.counts is None:
            self.counts = np.ones((len(self.label_names),), dtype=np.int64)
            self.counts[-1] = len(embs)
        else:
            self.counts = np.concatenate([self.counts, np.array([len(embs)], dtype=np.int64)], axis=0)

    def merge_identity(self, code: str, image_paths: Sequence[Path], embedder: FaceEmbedder, augmenter: Optional[Augmenter] = None) -> None:
        if self.templates is None or self.counts is None:
            raise RuntimeError("FaceBank vacío; carga o inscribe primero.")
        idx = self._index_of(code)
        if idx == -1:
            raise ValueError(f"No existe la identidad '{code}' en el facebank.")

        embs: List[np.ndarray] = []
        for p in image_paths:
            img = cv2.imread(str(p))
            if img is None:
                continue
            imgs = (augmenter.augment(img) if augmenter else [img])
            for im in imgs:
                emb, det = embedder.embed_array(im)
                if emb is not None:
                    embs.append(emb)
        if not embs:
            raise RuntimeError("No se obtuvieron embeddings para fusionar.")
        E = np.stack(embs, axis=0)
        new_sum = E.sum(axis=0)
        # Aproximamos el "suma previa" como template * count (suficientemente bien para consolidar)
        prev_template = self.templates[idx].astype(np.float64)
        prev_count = int(self.counts[idx])
        prev_sum = prev_template * max(prev_count, 1)
        merged = self._normalize(prev_sum + new_sum)
        self.templates[idx] = merged.astype(np.float32)
        self.counts[idx] = prev_count + E.shape[0]

    def predict_embedding(self, emb: np.ndarray, threshold: float) -> Tuple[str, float]:
        sims = self.templates @ emb  # (M,)
        i = int(np.argmax(sims))
        sim = float(sims[i])
        pred = self.label_names[i]
        if sim < threshold:
            return "desconocido", sim
        return pred, sim

    def predict_image(self, img_bgr: np.ndarray, embedder: FaceEmbedder, threshold: float, tta_flip: bool = True) -> Tuple[str, float]:
        emb, det = embedder.embed_array(img_bgr)
        if emb is None:
            return "sin_cara", 0.0
        if tta_flip:
            imgf = cv2.flip(img_bgr, 1)
            embf, detf = embedder.embed_array(imgf)
            if embf is not None:
                emb = emb + embf
                emb = self._normalize(emb)
        return self.predict_embedding(emb, threshold)

    def save(self, path_npz: Path) -> None:
        if self.templates is None:
            raise ValueError("FaceBank vacío.")
        np.savez(path_npz, templates=self.templates, label_names=np.array(self.label_names, dtype=object),
                 counts=(self.counts if self.counts is not None else np.ones((len(self.label_names),), dtype=np.int64)))

    @staticmethod
    def load(path_npz: Path) -> "FaceBank":
        bank = FaceBank()
        z = np.load(path_npz, allow_pickle=True)
        bank.templates = z["templates"]
        bank.label_names = list(z["label_names"])
        bank.counts = z["counts"] if "counts" in z.files else np.ones((len(bank.label_names),), dtype=np.int64)
        return bank


# -----------------------------
# High-level Recognizer
# -----------------------------
class Recognizer:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.embedder = FaceEmbedder(cfg)
        self.bank: Optional[FaceBank] = None

    def enroll_dataset(self, dataset_root: Path, out_dir: Path, use_aug: bool = True) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        aug = Augmenter(enable=use_aug)
        bank = FaceBank()
        bank.enroll_from_dir(dataset_root, self.embedder, aug)
        bank.save(out_dir / "facebank.npz")
        meta = {
            "model": self.cfg.model,
            "providers": self.cfg.providers,
            "min_score": self.cfg.min_score,
            "det_size": self.cfg.det_size,
            "num_identities": int(bank.templates.shape[0]),
            "label_names": bank.label_names,
            "counts": bank.counts.tolist() if bank.counts is not None else None,
        }
        (out_dir / "meta.json").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
        self.bank = bank

    def load_bank(self, path_npz: Path) -> None:
        self.bank = FaceBank.load(path_npz)

    def infer_path(self, img_path: Path, threshold: Optional[float] = None):
        if self.bank is None:
            raise RuntimeError("FaceBank no cargado. Llama a load_bank() o enroll_dataset().")
        img = cv2.imread(str(img_path))
        pred, sim = self.bank.predict_image(img, self.embedder, threshold or self.cfg.threshold, self.cfg.tta_flip)
        return {"pred": pred, "similarity": sim}

    def add_identity(self, code: str, images: Sequence[Path], use_aug: bool = True) -> None:
        if self.bank is None:
            raise RuntimeError("FaceBank no cargado.")
        aug = Augmenter(enable=use_aug)
        self.bank.add_identity(code, images, self.embedder, aug)

    def merge_identity(self, code: str, images: Sequence[Path], use_aug: bool = True) -> None:
        if self.bank is None:
            raise RuntimeError("FaceBank no cargado.")
        aug = Augmenter(enable=use_aug)
        self.bank.merge_identity(code, images, self.embedder, aug)

    def save_bank(self, out_npz: Path, out_meta: Optional[Path] = None) -> None:
        if self.bank is None:
            raise RuntimeError("FaceBank no cargado.")
        self.bank.save(out_npz)
        if out_meta is not None:
            meta = {
                "model": self.cfg.model,
                "providers": self.cfg.providers,
                "min_score": self.cfg.min_score,
                "det_size": self.cfg.det_size,
                "num_identities": int(self.bank.templates.shape[0]),
                "label_names": self.bank.label_names,
                "counts": self.bank.counts.tolist() if self.bank.counts is not None else None,
            }
            out_meta.write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
