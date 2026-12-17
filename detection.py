import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIR = "hasil detection"
EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def load_default_image():
    """Gambar contoh bawaan scikit-image (tanpa perlu download)."""
    from skimage import data
    rgb = data.astronaut()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def preprocess(img_bgr):
    """Langkah 1-2: grayscale lalu Gaussian blur untuk mengurangi noise."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.4)
    return gray, blur


def to_uint8(x):
    """Normalisasi hasil gradien ke rentang 0-255."""
    return cv2.normalize(np.abs(x), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def sobel(blur):
    gx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
    return to_uint8(np.hypot(gx, gy))


def prewitt(blur):
    kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
    ky = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float64)
    gx = cv2.filter2D(blur.astype(np.float64), -1, kx)
    gy = cv2.filter2D(blur.astype(np.float64), -1, ky)
    return to_uint8(np.hypot(gx, gy))


def laplacian(blur):
    return to_uint8(cv2.Laplacian(blur, cv2.CV_64F, ksize=3))


def canny(blur, sigma=0.33):
    """Threshold otomatis berdasarkan median intensitas."""
    med = np.median(blur)
    low = int(max(0, (1.0 - sigma) * med))
    high = int(min(255, (1.0 + sigma) * med))
    return cv2.Canny(blur, low, high)


def process(img_bgr, name="gambar"):
    gray, blur = preprocess(img_bgr)
    results = {
        "Asli (Grayscale)": gray,
        "Sobel": sobel(blur),
        "Prewitt": prewitt(blur),
        "Laplacian": laplacian(blur),
        "Canny": canny(blur),
    }

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for title, im in results.items():
        if title.startswith("Asli"):
            continue
        cv2.imwrite(os.path.join(OUTPUT_DIR, f"{name}_{title.lower()}.png"), im)

    fig, axes = plt.subplots(1, len(results), figsize=(18, 4))
    for ax, (title, im) in zip(axes, results.items()):
        ax.imshow(im, cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"{name}_perbandingan.png"), dpi=120)
    plt.close(fig)
    print(f"[OK] {name} -> folder '{OUTPUT_DIR}/'")


def main():
    target = sys.argv[1] if len(sys.argv) > 1 else None

    if target is None:
        process(load_default_image(), "astronaut")
    elif os.path.isdir(target):
        files = [f for f in sorted(os.listdir(target)) if f.lower().endswith(EXT)]
        if not files:
            print("Tidak ada gambar di folder tersebut.")
        for f in files:
            img = cv2.imread(os.path.join(target, f))
            if img is None:
                print(f"[SKIP] {f} gagal dibaca")
                continue
            process(img, os.path.splitext(f)[0])
    else:
        img = cv2.imread(target)
        if img is None:
            sys.exit(f"Gambar '{target}' tidak ditemukan / gagal dibaca.")
        process(img, os.path.splitext(os.path.basename(target))[0])


if __name__ == "__main__":
    main()