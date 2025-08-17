from pathlib import Path
import cv2

root = Path('data/dataset_raw')
for person_dir in root.iterdir():
    if not person_dir.is_dir(): continue
    imgs = list(person_dir.glob('*.*'))
    if not imgs: continue
    img0 = cv2.imread(str(imgs[0]))
    if img0 is None: 
        continue
    h, w = img0.shape[:2]
    variants = []
    variants.append(cv2.flip(img0, 1))                     # flip
    for a in [0.9, 1.1]:                                   # brillo/contraste
        variants.append(cv2.convertScaleAbs(img0, alpha=a, beta=0))
    variants.append(cv2.GaussianBlur(img0, (3,3), 0.8))    # blur
    for ang in [-8, -4, 4, 8]:                             # rotaciones
        M = cv2.getRotationMatrix2D((w/2, h/2), ang, 1.0)
        variants.append(cv2.warpAffine(img0, M, (w, h), borderMode=cv2.BORDER_REPLICATE))

    for i, im in enumerate(variants, 1):
        cv2.imwrite(str(person_dir / f'aug_{i:02d}.jpg'), im)
print('Augmentations listas.')
