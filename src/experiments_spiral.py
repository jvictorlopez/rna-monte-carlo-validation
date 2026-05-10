import numpy as np
from . import config
from .data_spiral import load_spiral
from .utils import train_test_split_random, normalize_train_test, normalize_all, save_csv_table, save_json
from .metrics import binary_confusion_matrix, binary_metrics
from .plots import plot_spiral_scatter, plot_confusion_matrix, plot_learning_curve, plot_boxplot, plot_decision_boundary
from .models.perceptron import Perceptron
from .models.adaline import Adaline
from .models.mlp import MLP
from .models.rbf import RBFNetwork


def _model_factory(name, params, seed):
    if name == "perceptron":
        return Perceptron(seed=seed, **params)
    if name == "adaline":
        return Adaline(seed=seed, **params)
    if name == "mlp":
        return MLP(seed=seed, **params)
    if name == "rbf":
        return RBFNetwork(seed=seed, **params)
    raise ValueError(name)


def _write_hyperparameters(params, mode):
    path = config.REPORT_DIR / "hyperparameters_stage1.md"
    with path.open("w", encoding="utf-8") as f:
        f.write("# Hiperparâmetros da Etapa 1\n\n")
        f.write(f"Modo executado: `{mode}`. As escolhas priorizam reprodutibilidade, estabilidade numérica e custo compatível com Monte Carlo.\n\n")
        f.write(f"- Perceptron: lr={params['perceptron']['lr']}, épocas={params['perceptron']['epochs']}, bias interno, parada por épocas máximas ou erro zero.\n")
        f.write(f"- ADALINE: lr={params['adaline']['lr']}, épocas={params['adaline']['epochs']}, treinamento LMS em lote com saída linear e limiar bipolar na predição.\n")
        f.write(f"- MLP: camadas escondidas={params['mlp']['hidden_layers']}, lr={params['mlp']['lr']}, épocas={params['mlp']['epochs']}, tanh nas camadas e MSE.\n")
        f.write(f"- RBF: centros={params['rbf']['k']}, k-means com {params['rbf']['kmeans_iters']} iterações máximas, sigma médio pelas distâncias entre centros e saída por pseudo-inversa.\n")


def _summarize_metric(rows, metric):
    out = []
    for model in config.MODEL_NAMES:
        vals = np.array([float(r[metric]) for r in rows if r["Model"] == model], dtype=float)
        out.append({"Model": model, "Mean": vals.mean(), "Std": vals.std(), "Max": vals.max(), "Min": vals.min()})
    return out


def _underfit_overfit(X, y, fast=False):
    X_train, X_test, y_train, y_test, _, _ = train_test_split_random(X, y, config.TRAIN_RATIO, config.SEED)
    Xtr, Xte, mean, std = normalize_train_test(X_train, X_test)
    cases = [
        ("mlp_underfit", MLP(hidden_layers=[2], lr=0.01, epochs=60 if fast else 250, seed=config.SEED)),
        ("mlp_good", MLP(hidden_layers=[16, 8], lr=0.01, epochs=80 if fast else 500, seed=config.SEED + 1)),
        ("mlp_overfit", MLP(hidden_layers=[128, 64], lr=0.01, epochs=80 if fast else 300, seed=config.SEED + 2)),
        ("rbf_underfit", RBFNetwork(k=3, kmeans_iters=20 if fast else 50, seed=config.SEED)),
        ("rbf_good", RBFNetwork(k=20 if fast else 30, kmeans_iters=20 if fast else 50, seed=config.SEED + 1)),
        ("rbf_overfit", RBFNetwork(k=min(150, Xtr.shape[0]), kmeans_iters=15 if fast else 35, seed=config.SEED + 2)),
    ]
    lines = ["# Discussão de underfitting e overfitting — Etapa 1\n"]
    confusion_records = []
    for name, model in cases:
        model.fit(Xtr, y_train)
        pred = model.predict(Xte)
        m = binary_metrics(y_test, pred)
        cm = binary_confusion_matrix(y_test, pred)["matrix"]
        plot_confusion_matrix(cm, ["-1", "+1"], f"{name} - matriz de confusão", config.FIGURES_DIR / f"stage1_under_over_confusion_{name}.png")
        plot_learning_curve(model.get_learning_curve(), f"{name} - curva de aprendizado", config.FIGURES_DIR / f"stage1_under_over_learning_{name}.png")
        plot_decision_boundary(model, X, y, mean, std, f"{name} - fronteira de decisão", config.FIGURES_DIR / f"stage1_under_over_boundary_{name}.png")
        confusion_records.append({"path": f"outputs/figures/stage1_under_over_confusion_{name}.png", "expected": int(y_test.size), "total": int(cm.sum())})
        lines.append(f"## {name}\n")
        lines.append("Métricas: " + ", ".join([f"{k}={v:.4f}" for k, v in m.items()]) + ".\n")
        if "underfit" in name:
            lines.append("A configuração é propositalmente pequena e tende a ter alta tendência, com fronteiras pouco flexíveis.\n")
        elif "overfit" in name:
            lines.append("A configuração é propositalmente grande e pode ajustar detalhes do treino, aumentando variância em novas divisões.\n")
        else:
            lines.append("A configuração intermediária busca equilibrar flexibilidade e generalização para o conjunto espiral.\n")
    (config.REPORT_DIR / "stage1_underfit_overfit_discussion.md").write_text("\n".join(lines), encoding="utf-8")
    return confusion_records


def run_stage1(mode="quick"):
    settings = config.QUICK if mode == "quick" else config.FULL
    params = settings["stage1"]
    fast = mode == "quick"
    X, y, csv_path = load_spiral()
    X_norm, _, _ = normalize_all(X)
    plot_spiral_scatter(X, y, config.FIGURES_DIR / "stage1_spiral_scatter.png")
    _write_hyperparameters(params, mode)
    confusion_records = _underfit_overfit(X, y, fast=fast)
    rows = []
    best_worst = {m: {met: {"best": None, "worst": None} for met in config.METRIC_NAMES} for m in config.MODEL_NAMES}
    rounds = settings["stage1_rounds"]
    for r in range(rounds):
        seed = config.SEED + r
        X_train, X_test, y_train, y_test, _, _ = train_test_split_random(X_norm, y, config.TRAIN_RATIO, seed)
        Xtr, Xte, _, _ = normalize_train_test(X_train, X_test)
        for model_name in config.MODEL_NAMES:
            model = _model_factory(model_name, params[model_name], seed + 1000)
            model.fit(Xtr, y_train)
            pred = model.predict(Xte)
            m = binary_metrics(y_test, pred)
            cm = binary_confusion_matrix(y_test, pred)["matrix"]
            row = {"Round": r + 1, "Model": model_name}
            row.update(m)
            rows.append(row)
            for metric, value in m.items():
                rec = {"value": value, "cm": cm.copy(), "curve": model.get_learning_curve(), "test_total": int(y_test.size)}
                slot = best_worst[model_name][metric]
                if slot["best"] is None or value > slot["best"]["value"]:
                    slot["best"] = rec
                if slot["worst"] is None or value < slot["worst"]["value"]:
                    slot["worst"] = rec
    fields = ["Round", "Model"] + config.METRIC_NAMES
    save_csv_table(config.TABLES_DIR / "stage1_all_rounds_metrics.csv", rows, fields)
    for metric in config.METRIC_NAMES:
        table = _summarize_metric(rows, metric)
        save_csv_table(config.TABLES_DIR / f"stage1_{metric}.csv", table, ["Model", "Mean", "Std", "Max", "Min"])
        values_by_model = {model: [float(r[metric]) for r in rows if r["Model"] == model] for model in config.MODEL_NAMES}
        plot_boxplot(values_by_model, metric, f"Etapa 1 - {metric}", config.FIGURES_DIR / f"stage1_boxplot_{metric}.png")
    for model_name in config.MODEL_NAMES:
        for metric in config.METRIC_NAMES:
            for kind in ["best", "worst"]:
                rec = best_worst[model_name][metric][kind]
                cpath = config.FIGURES_DIR / f"stage1_confusion_{model_name}_{metric}_{kind}.png"
                lpath = config.FIGURES_DIR / f"stage1_learning_{model_name}_{metric}_{kind}.png"
                plot_confusion_matrix(rec["cm"], ["-1", "+1"], f"{model_name} {metric} {kind}", cpath)
                plot_learning_curve(rec["curve"], f"{model_name} {metric} {kind}", lpath)
                confusion_records.append({"path": str(cpath.relative_to(config.ROOT_DIR)), "expected": rec["test_total"], "total": int(rec["cm"].sum())})
    acc_summary = _summarize_metric(rows, "accuracy")
    lines = ["# Discussão dos resultados da Etapa 1\n", f"Foram executadas {rounds} rodadas Monte Carlo com split 80/20. O arquivo usado foi `{csv_path.name}`."]
    best = max(acc_summary, key=lambda r: float(r["Mean"]))
    lines.append(f"A maior acurácia média foi obtida por {best['Model']} com média {float(best['Mean']):.4f}.")
    lines.append("As métricas foram implementadas manualmente a partir de TP, TN, FP e FN; os boxplots mostram a dispersão entre divisões aleatórias.")
    (config.REPORT_DIR / "stage1_results_discussion.md").write_text("\n\n".join(lines), encoding="utf-8")
    save_json(config.LOGS_DIR / "stage1_confusion_totals.json", confusion_records)
    return {"rows": rows, "confusion_records": confusion_records}
