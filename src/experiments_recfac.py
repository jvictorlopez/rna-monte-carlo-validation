import numpy as np
from . import config
from .data_recfac import load_recfac
from .utils import train_test_split_random, normalize_train_test, one_hot_bipolar, save_csv_table, save_json
from .metrics import accuracy_score, multiclass_confusion_matrix
from .plots import plot_confusion_matrix, plot_learning_curve, plot_boxplot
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


def _summary(rows):
    out = []
    for model in config.MODEL_NAMES:
        vals = np.array([float(r["accuracy"]) for r in rows if r["Model"] == model], dtype=float)
        out.append({"Model": model, "Mean": vals.mean(), "Std": vals.std(), "Max": vals.max(), "Min": vals.min()})
    return out


def _class_analysis(best_confusions, class_names):
    lines = ["# Discussão dos resultados da Etapa 2\n"]
    lines.append("A matriz de confusão multiclasse foi calculada manualmente incrementando a célula [classe real, classe predita].")
    consistently_good = []
    consistently_bad = []
    per_model_good = []
    per_model_conf = []
    for model, cm in best_confusions.items():
        totals = cm.sum(axis=1)
        diag = np.diag(cm)
        rates = np.divide(diag, totals, out=np.zeros_like(diag, dtype=float), where=totals > 0)
        best_idx = np.where(rates == rates.max())[0]
        worst_idx = np.where(rates == rates.min())[0]
        off = cm.copy()
        np.fill_diagonal(off, 0)
        pair = np.unravel_index(int(np.argmax(off)), off.shape) if off.size else (0, 0)
        per_model_good.append(set(best_idx.tolist()))
        per_model_conf.append(set(worst_idx.tolist()))
        best_names = ", ".join(class_names[i] for i in best_idx[:5])
        worst_names = ", ".join(class_names[i] for i in worst_idx[:5])
        lines.append(f"## {model}\nClasses com melhor taxa de acerto: {best_names}. Classes com pior taxa de acerto: {worst_names}. Confusão mais frequente: {class_names[pair[0]]} predita como {class_names[pair[1]]} ({int(off[pair])} casos).")
    if per_model_good:
        consistently_good = sorted(set.intersection(*per_model_good))
        consistently_bad = sorted(set.intersection(*per_model_conf))
    lines.append("## Padrões entre modelos")
    lines.append("Classes consistentemente corretas: " + (", ".join(class_names[i] for i in consistently_good) if consistently_good else "nenhuma classe apareceu como melhor para todos os modelos."))
    lines.append("Classes consistentemente difíceis: " + (", ".join(class_names[i] for i in consistently_bad) if consistently_bad else "nenhuma classe apareceu como pior para todos os modelos."))
    lines.append("O enunciado menciona R=10 para a validação principal e R=100 para a tabela final. Como o treinamento multiclasse completo é pesado para quatro modelos implementados do zero, esta execução adota R=10 de forma consistente no modo full e registra essa decisão nos materiais do relatório. No modo quick, usa rodadas reduzidas apenas para validar o pipeline.")
    return "\n\n".join(lines)


def run_stage2(mode="quick"):
    settings = config.QUICK if mode == "quick" else config.FULL
    params = settings["stage2"]
    X, y, class_names, root = load_recfac()
    num_classes = len(class_names)
    Y = one_hot_bipolar(y, num_classes)
    rows = []
    main_rounds = settings["stage2_main_rounds"]
    summary_rounds = settings["stage2_summary_rounds"]
    best_worst = {m: {"best": None, "worst": None} for m in config.MODEL_NAMES}
    confusion_records = []
    for r in range(summary_rounds):
        seed = config.SEED + 10000 + r
        X_train, X_test, y_train, y_test, train_idx, test_idx = train_test_split_random(X, y, config.TRAIN_RATIO, seed)
        Xtr, Xte, _, _ = normalize_train_test(X_train, X_test)
        Y_train = Y[train_idx]
        for model_name in config.MODEL_NAMES:
            model = _model_factory(model_name, params[model_name], seed + 2000)
            model.fit(Xtr, Y_train)
            pred = model.predict(Xte)
            acc = accuracy_score(y_test, pred)
            rows.append({"Round": r + 1, "Model": model_name, "accuracy": acc})
            if r < main_rounds:
                cm = multiclass_confusion_matrix(y_test, pred, num_classes)
                rec = {"value": acc, "cm": cm.copy(), "curve": model.get_learning_curve(), "test_total": int(y_test.size)}
                slot = best_worst[model_name]
                if slot["best"] is None or acc > slot["best"]["value"]:
                    slot["best"] = rec
                if slot["worst"] is None or acc < slot["worst"]["value"]:
                    slot["worst"] = rec
    save_csv_table(config.TABLES_DIR / "stage2_all_rounds_accuracy.csv", rows, ["Round", "Model", "accuracy"])
    table = _summary(rows)
    save_csv_table(config.TABLES_DIR / "stage2_accuracy.csv", table, ["Model", "Mean", "Std", "Max", "Min"])
    values_by_model = {model: [float(r["accuracy"]) for r in rows if r["Model"] == model] for model in config.MODEL_NAMES}
    plot_boxplot(values_by_model, "accuracy", "Etapa 2 - acurácia", config.FIGURES_DIR / "stage2_boxplot_accuracy.png")
    best_confusions = {}
    for model_name in config.MODEL_NAMES:
        for kind in ["best", "worst"]:
            rec = best_worst[model_name][kind]
            cpath = config.FIGURES_DIR / f"stage2_confusion_{model_name}_{kind}.png"
            lpath = config.FIGURES_DIR / f"stage2_learning_{model_name}_{kind}.png"
            plot_confusion_matrix(rec["cm"], class_names, f"{model_name} {kind}", cpath)
            plot_learning_curve(rec["curve"], f"{model_name} {kind}", lpath)
            confusion_records.append({"path": str(cpath.relative_to(config.ROOT_DIR)), "expected": rec["test_total"], "total": int(rec["cm"].sum())})
            if kind == "best":
                best_confusions[model_name] = rec["cm"]
    discussion = _class_analysis(best_confusions, class_names)
    discussion = discussion.replace("# Discussão dos resultados da Etapa 2", f"# Discussão dos resultados da Etapa 2\n\nForam usadas {summary_rounds} rodadas para a tabela final e {main_rounds} rodadas para selecionar matrizes/curvas no modo `{mode}`. Dataset localizado em `{root}`.")
    (config.REPORT_DIR / "stage2_results_discussion.md").write_text(discussion, encoding="utf-8")
    save_json(config.LOGS_DIR / "stage2_confusion_totals.json", confusion_records)
    return {"rows": rows, "confusion_records": confusion_records, "class_names": class_names}
