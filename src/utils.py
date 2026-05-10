import csv
import json
import os
from pathlib import Path
import numpy as np
from . import config


def ensure_dirs():
    for path in [config.DATA_DIR, config.FIGURES_DIR, config.TABLES_DIR, config.LOGS_DIR, config.REPORT_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def train_test_split_random(X, y, train_ratio=0.8, seed=42):
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    idx = rng.permutation(n)
    n_train = int(round(n * train_ratio))
    train_idx = idx[:n_train]
    test_idx = idx[n_train:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx], train_idx, test_idx


def normalize_train_test(X_train, X_test, eps=1e-8):
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std = np.where(std < eps, 1.0, std)
    return (X_train - mean) / std, (X_test - mean) / std, mean, std


def normalize_all(X, eps=1e-8):
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < eps, 1.0, std)
    return (X - mean) / std, mean, std


def one_hot_bipolar(labels, num_classes):
    labels = np.asarray(labels, dtype=int)
    Y = -np.ones((labels.size, num_classes), dtype=float)
    Y[np.arange(labels.size), labels] = 1.0
    return Y


def save_csv_table(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def read_csv_dicts(path):
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def append_log(path, message):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(str(message).rstrip() + "\n")


def sanitize_model_name(name):
    return name.lower().replace(" ", "_")


def verify_no_forbidden_imports():
    forbidden = ["pandas", "sklearn", "scipy", "tensorflow", "keras", "torch", "statsmodels"]
    checked = []
    violations = []
    for base in [config.ROOT_DIR / "main.py", config.ROOT_DIR / "src"]:
        paths = [base] if base.is_file() else list(base.rglob("*.py"))
        for path in paths:
            checked.append(str(path.relative_to(config.ROOT_DIR)))
            text = path.read_text(encoding="utf-8")
            for name in forbidden:
                if f"import {name}" in text or f"from {name}" in text:
                    violations.append(f"{path.relative_to(config.ROOT_DIR)}: {name}")
    return violations, checked


def list_files(directory, suffix=None):
    directory = Path(directory)
    if not directory.exists():
        return []
    files = [p for p in directory.rglob("*") if p.is_file()]
    if suffix:
        files = [p for p in files if p.name.endswith(suffix)]
    return sorted(files)
