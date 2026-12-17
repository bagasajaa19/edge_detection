"""
Evaluasi Edge Detection pada BSDS500 (versi fleksibel)
------------------------------------------------------
Letakkan file ini satu folder dengan edge_detection.py, lalu jalankan:

    python bsds.py "C:\\path\\ke\\folder\\dataset" test 20

Folder dataset adalah folder yang LANGSUNG berisi 'images' dan
'ground_truth' (atau 'groundTruth').

Argumen:
    1) path folder dataset
    2) split: train / val / test      (default: test)
    3) jumlah gambar maksimal         (default: 50)

Instalasi tambahan:  pip install scipy
"""
import glob
import os
import sys

import cv2
import numpy as np
from scipy.io import loadmat
from scipy.ndimage import distance_transform_edt

from detection import canny, laplacian, preprocess, prewitt, sobel

TOLERANCE = 3  # piksel
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
GT_FOLDER_NAMES = ["ground_truth", "groundTruth", "GroundTruth", "groundtruth", "Ground_Truth"]


def find_dir(root, candidates):
    """Cari subfolder dengan salah satu nama kandidat (tidak peduli besar/kecil huruf)."""
    lower = {d.lower(): d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))}
    for c in candidates:
        if c.lower() in lower:
            return os.path.join(root, lower[c.lower()])
    return None


def find_split(base, split):
    """Masuk ke subfolder split (train/val/test) bila ada; kalau tidak, pakai base."""
    sub = find_dir(base, [split])
    return sub if sub else base


def binarize(edge_map):
    _, b = cv2.threshold(edge_map, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return b > 0


def load_gt(gt_dir, name):
    """Baca ground truth (.mat atau gambar). Kembalikan list peta tepi boolean."""
    mat_path = os.path.join(gt_dir, name + ".mat")
    if os.path.exists(mat_path):
        m = loadmat(mat_path)
        g = m["groundTruth"]
        return [g[0, i]["Boundaries"][0, 0].astype(bool) for i in range(g.shape[1])]

    for ext in IMG_EXT:
        p = os.path.join(gt_dir, name + ext)
        if os.path.exists(p):
            im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            return [im > 127]
    return None


def evaluate(pred, gts, tol=TOLERANCE):
    gt_union = np.any(gts, axis=0)
    d_gt = distance_transform_edt(~gt_union)
    d_pred = distance_transform_edt(~pred)

    precision = (d_gt[pred] <= tol).mean() if pred.any() else 0.0
    recalls = [(d_pred[g] <= tol).mean() for g in gts if g.any()]
    recall = float(np.mean(recalls)) if recalls else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    root = sys.argv[1]
    split = sys.argv[2] if len(sys.argv) > 2 else "test"
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 50

    if not os.path.isdir(root):
        sys.exit(f"Folder tidak ditemukan: {root}\nPastikan path diberi tanda kutip.")

    # Cari folder gambar dan ground truth
    img_base = find_dir(root, ["images"])
    gt_base = find_dir(root, GT_FOLDER_NAMES)
    if img_base is None or gt_base is None:
        print("Folder 'images' atau 'ground_truth' tidak ditemukan di:", root)
        print("Isi folder tersebut:", os.listdir(root))
        sys.exit(1)

    img_dir = find_split(img_base, split)
    gt_dir = find_split(gt_base, split)
    print("Folder gambar      :", img_dir)
    print("Folder ground truth:", gt_dir)

    paths = sorted(p for p in glob.glob(os.path.join(img_dir, "*")) if p.lower().endswith(IMG_EXT))[:limit]
    if not paths:
        sys.exit(f"Tidak ada gambar di: {img_dir}")

    methods = {"Sobel": sobel, "Prewitt": prewitt, "Laplacian": laplacian, "Canny": canny}
    scores = {k: [] for k in methods}
    skipped = 0

    for i, p in enumerate(paths, 1):
        name = os.path.splitext(os.path.basename(p))[0]
        gts = load_gt(gt_dir, name)
        if gts is None:
            skipped += 1
            print(f"[SKIP] ground truth untuk {name} tidak ditemukan")
            continue

        img = cv2.imread(p)
        _, blur = preprocess(img)
        for mname, fn in methods.items():
            pred = binarize(fn(blur))
            if pred.shape != gts[0].shape:
                pred = cv2.resize(pred.astype(np.uint8), gts[0].shape[::-1],
                                  interpolation=cv2.INTER_NEAREST).astype(bool)
            scores[mname].append(evaluate(pred, gts))
        print(f"[{i}/{len(paths)}] {name}")

    n = len(scores["Canny"])
    if n == 0:
        sys.exit(f"Tidak ada gambar yang berhasil diproses ({skipped} dilewati). "
                 f"Cek nama file di folder ground truth.")

    print(f"\nHasil rata-rata pada {n} gambar ({split}), toleransi {TOLERANCE}px")
    print(f"{'Metode':<10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    for mname, s in scores.items():
        p, r, f = np.mean(s, axis=0)
        print(f"{mname:<10} {p:>10.3f} {r:>10.3f} {f:>10.3f}")


if __name__ == "__main__":
    main()