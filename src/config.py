from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"
LOGS_DIR = OUTPUT_DIR / "logs"
REPORT_DIR = OUTPUT_DIR / "report_materials"

SPIRAL_CANDIDATES = [ROOT_DIR / "spiral_d (1).csv", DATA_DIR / "spiral_d.csv", ROOT_DIR / "spiral_d.csv"]
RECFAC_CANDIDATES = [ROOT_DIR / "RecFac", DATA_DIR / "RecFac"]
RECFAC_ZIP_CANDIDATES = [ROOT_DIR / "RecFac.zip", DATA_DIR / "RecFac.zip"]
IMAGE_SIZE = (30, 30)
SEED = 42
TRAIN_RATIO = 0.8
MODEL_NAMES = ["perceptron", "adaline", "mlp", "rbf"]
METRIC_NAMES = ["accuracy", "sensitivity", "specificity", "precision", "f1_score"]

QUICK = {
    "stage1_rounds": 2,
    "stage2_main_rounds": 2,
    "stage2_summary_rounds": 2,
    "stage1": {
        "perceptron": {"lr": 0.01, "epochs": 20},
        "adaline": {"lr": 0.001, "epochs": 25},
        "mlp": {"hidden_layers": [8], "lr": 0.01, "epochs": 30},
        "rbf": {"k": 10, "kmeans_iters": 20},
    },
    "stage2": {
        "perceptron": {"lr": 0.001, "epochs": 10},
        "adaline": {"lr": 0.0005, "epochs": 12},
        "mlp": {"hidden_layers": [32], "lr": 0.005, "epochs": 15},
        "rbf": {"k": 25, "kmeans_iters": 15},
    },
}

FULL = {
    "stage1_rounds": 500,
    "stage2_main_rounds": 10,
    "stage2_summary_rounds": 10,
    "stage1": {
        "perceptron": {"lr": 0.01, "epochs": 200},
        "adaline": {"lr": 0.001, "epochs": 300},
        "mlp": {"hidden_layers": [16, 8], "lr": 0.01, "epochs": 500},
        "rbf": {"k": 30, "kmeans_iters": 50},
    },
    "stage2": {
        "perceptron": {"lr": 0.001, "epochs": 100},
        "adaline": {"lr": 0.0005, "epochs": 150},
        "mlp": {"hidden_layers": [64], "lr": 0.005, "epochs": 250},
        "rbf": {"k": 80, "kmeans_iters": 35},
    },
}
