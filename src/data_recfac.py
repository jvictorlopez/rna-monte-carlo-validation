import zipfile
from pathlib import Path
import cv2
import numpy as np
from . import config
from .utils import append_log
from .plots import plot_recfac_samples

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".pgm", ".tif", ".tiff"}


def find_recfac_root():
    for path in config.RECFAC_CANDIDATES:
        if path.exists() and path.is_dir():
            return path
    for zpath in config.RECFAC_ZIP_CANDIDATES:
        if zpath.exists():
            out = config.DATA_DIR / "RecFac_extracted"
            out.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(out)
            candidates = [p for p in out.rglob("*") if p.is_dir() and p.name.lower() == "recfac"]
            return candidates[0] if candidates else out
    raise FileNotFoundError("Pasta RecFac ou RecFac.zip não encontrada.")


def infer_label(path, root):
    rel = path.relative_to(root)
    if len(rel.parts) > 1:
        return rel.parts[0]
    stem = path.stem
    for sep in ["_", "-", " "]:
        if sep in stem:
            return stem.split(sep)[0]
    return stem


def load_recfac():
    root = find_recfac_root()
    files = sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS])
    log_path = config.LOGS_DIR / "stage2_image_loading.log"
    X, labels, raw_images = [], [], []
    class_names = sorted({infer_label(p, root) for p in files})
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    for path in files:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            append_log(log_path, f"Falha ao carregar imagem: {path}")
            continue
        label = infer_label(path, root)
        resized = cv2.resize(img, config.IMAGE_SIZE, interpolation=cv2.INTER_AREA)
        raw_images.append(resized.copy())
        X.append(resized.astype(float).reshape(-1) / 255.0)
        labels.append(class_to_idx[label])
    X = np.asarray(X, dtype=float)
    y = np.asarray(labels, dtype=int)
    report = config.REPORT_DIR / "stage2_detected_classes.md"
    with report.open("w", encoding="utf-8") as f:
        f.write("# Classes detectadas na RecFac\n\n")
        f.write(f"Total de classes: {len(class_names)}\n\n")
        f.write(f"Total de imagens válidas: {len(y)}\n\n")
        if len(class_names) != 20 or len(y) != 640:
            f.write("Observação: o total difere do esperado exato de 20 classes e 640 imagens; a execução continuará com os dados válidos encontrados.\n\n")
        for name in class_names:
            f.write(f"- {name}: {int(np.sum(y == class_to_idx[name]))} imagens\n")
    if raw_images:
        plot_recfac_samples(raw_images, y, class_names, config.FIGURES_DIR / "stage2_recfac_samples.png")
    return X, y, class_names, root
