import numpy as np
from . import config


def find_spiral_csv():
    for path in config.SPIRAL_CANDIDATES:
        if path.exists():
            return path
    matches = sorted(config.ROOT_DIR.glob("**/spiral*.csv"))
    if matches:
        return matches[0]
    raise FileNotFoundError("Arquivo spiral_d.csv ou spiral_d (1).csv não encontrado.")


def load_spiral():
    path = find_spiral_csv()
    data = np.loadtxt(path, delimiter=",")
    X = data[:, :2].astype(float)
    raw_y = data[:, 2]
    vals = np.unique(raw_y)
    if vals.size != 2:
        raise ValueError(f"Esperadas 2 classes no spiral, encontradas: {vals}")
    y = np.where(raw_y == vals.max(), 1, -1).astype(int)
    return X, y, path
