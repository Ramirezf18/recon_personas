from pathlib import Path
import cv2, numpy as np, yaml
from insightface.app import FaceAnalysis

CFG = Path('config/app.yaml')
FACEBANK = Path('data/facebank/facebank.npz')
SAMPLES = Path('data/samples')

cfg = yaml.safe_load(open(CFG, 'r', encoding='utf-8'))
model = cfg.get('model', 'buffalo_l')
providers = cfg.get('providers', ['CPUExecutionProvider'])
min_score = float(cfg.get('min_score', 0.30))
threshold = float(cfg.get('threshold', 0.45))
det_size = cfg.get('det_size', [640,640])
tta_flip = bool(cfg.get('tta_flip', True))

app = FaceAnalysis(name=model, providers=providers)
app.prepare(ctx_id=0, det_size=tuple(det_size))

bank = np.load(FACEBANK, allow_pickle=True)
templates = bank['templates']
label_names = bank['label_names']

def predict(img):
    faces = app.get(img)
    if not faces:
        return 'sin_cara', 0.0
    face = max(faces, key=lambda f: float(f.det_score))
    if float(face.det_score) < min_score:
        return 'baja_conf_det', float(face.det_score)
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
    return pred, sim

def main():
    exts = {'.jpg','.jpeg','.png','.bmp','.webp'}
    imgs = [p for p in SAMPLES.rglob('*') if p.suffix.lower() in exts]
    for p in imgs:
        img = cv2.imread(str(p))
        pred, sim = predict(img)
        print(f'{p.name}: {pred} (sim={sim:.3f})')

if __name__ == '__main__':
    main()
