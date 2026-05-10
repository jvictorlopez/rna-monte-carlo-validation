import csv
import json
from pathlib import Path
from . import config
from .utils import verify_no_forbidden_imports, list_files


def _read_rows(path):
    if not Path(path).exists():
        return []
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _best_from_table(path):
    rows = _read_rows(path)
    if not rows:
        return "resultado indisponível"
    best = max(rows, key=lambda r: float(r["Mean"]))
    return f"{best['Model']} obteve a maior média ({float(best['Mean']):.4f})"


def generate_report(mode):
    stage1_tables = sorted(p for p in config.TABLES_DIR.glob("stage1*.csv"))
    stage2_tables = sorted(p for p in config.TABLES_DIR.glob("stage2*.csv"))
    figures = sorted(config.FIGURES_DIR.glob("*.png"))
    path = config.REPORT_DIR / "RELATORIO_BASE.md"
    lines = []
    lines.append("# Título")
    lines.append("Redes Neurais Artificiais aplicadas à classificação espiral e ao reconhecimento facial RecFac")
    lines.append("# Resumo")
    lines.append(f"Este relatório base foi gerado automaticamente a partir da execução `{mode}`. Os resultados numéricos foram lidos dos arquivos CSV gerados, sem inserção manual de valores. Foram implementados Perceptron Simples, ADALINE, MLP e RBF apenas com NumPy e bibliotecas permitidas.")
    lines.append("# Metodologia")
    lines.append("As amostras foram organizadas nas linhas de `X`, isto é, `X.shape = (N, p)`. Essa convenção é equivalente à formulação `R^(p+1 x N)` do enunciado após transposição e inclusão do bias internamente nos modelos que usam bias explícito.")
    lines.append("## Etapa 1 — Classificação bidimensional com spiral_d.csv")
    lines.append("O arquivo `spiral_d (1).csv` foi carregado com NumPy, usando as duas primeiras colunas como atributos e a terceira como classe. As classes foram convertidas para o formato bipolar {-1, +1}; as divisões Monte Carlo usaram 80% treino e 20% teste, com normalização calculada no treino e aplicada ao teste.")
    lines.append("## Etapa 2 — Reconhecimento facial com RecFac")
    lines.append("As imagens foram lidas em escala de cinza com OpenCV, redimensionadas para 30x30, normalizadas para [0, 1] e achatadas para 900 atributos. Cada subpasta foi tratada como uma classe, e o alvo multiclasse foi codificado como one-hot bipolar.")
    lines.append("# Resultados")
    lines.append("## Resultados da Etapa 1")
    lines.append(f"Resumo de acurácia: {_best_from_table(config.TABLES_DIR / 'stage1_accuracy.csv')}. As demais métricas estão nas tabelas geradas e foram calculadas manualmente a partir das matrizes TP/TN/FP/FN.")
    lines.append("Tabelas da Etapa 1:")
    for t in stage1_tables:
        lines.append(f"- `{t.relative_to(config.ROOT_DIR)}`: resultados por rodada ou resumo estatístico da métrica indicada no nome do arquivo.")
    lines.append("## Resultados da Etapa 2")
    lines.append(f"Resumo de acurácia: {_best_from_table(config.TABLES_DIR / 'stage2_accuracy.csv')}. A avaliação multiclasse usa matriz CxC implementada manualmente e acurácia como métrica principal.")
    lines.append("Tabelas da Etapa 2:")
    for t in stage2_tables:
        lines.append(f"- `{t.relative_to(config.ROOT_DIR)}`: acurácias por rodada ou resumo estatístico final.")
    lines.append("Figuras geradas:")
    for fig in figures:
        name = fig.name
        if "confusion" in name:
            meaning = "matriz de confusão"
        elif "learning" in name:
            meaning = "curva de aprendizado"
        elif "boxplot" in name:
            meaning = "dispersão da métrica nas rodadas Monte Carlo"
        elif "boundary" in name:
            meaning = "fronteira de decisão bidimensional"
        elif "scatter" in name:
            meaning = "distribuição inicial dos dados"
        elif "samples" in name:
            meaning = "montagem de exemplos da RecFac"
        else:
            meaning = "figura auxiliar do experimento"
        lines.append(f"- `{fig.relative_to(config.ROOT_DIR)}`: {meaning}.")
    lines.append("Hiperparâmetros e underfitting/overfitting:")
    lines.append("- `outputs/report_materials/hyperparameters_stage1.md`: escolhas de taxa de aprendizagem, épocas, camadas e centros.")
    lines.append("- `outputs/report_materials/stage1_underfit_overfit_discussion.md`: comparação entre topologias subdimensionadas, intermediárias e superdimensionadas para MLP e RBF.")
    lines.append("- `outputs/report_materials/stage2_results_discussion.md`: análise das classes mais acertadas, mais confundidas e nota sobre a inconsistência R=10 versus R=100 no enunciado.")
    lines.append("# Conclusões")
    lines.append("Os quatro modelos foram implementados do zero e avaliados nos dois problemas. A Etapa 1 permite comparar comportamento de classificadores lineares e não lineares em dados espirais; a Etapa 2 avalia a extensão multiclasse no reconhecimento facial. Para o artigo final, recomenda-se copiar os valores diretamente dos CSVs gerados e selecionar as figuras mais relevantes conforme a discussão.")
    path.write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    return path


def validate_outputs(mode):
    failures = []
    notes = []
    violations, checked = verify_no_forbidden_imports()
    if violations:
        failures.append("Imports proibidos encontrados: " + "; ".join(violations))
    else:
        notes.append(f"Imports verificados em {len(checked)} arquivos Python.")
    for d in [config.FIGURES_DIR, config.TABLES_DIR, config.LOGS_DIR, config.REPORT_DIR]:
        if not d.exists():
            failures.append(f"Diretório ausente: {d}")
    required_stage1 = [config.TABLES_DIR / f"stage1_{m}.csv" for m in config.METRIC_NAMES] + [config.TABLES_DIR / "stage1_all_rounds_metrics.csv"]
    required_stage2 = [config.TABLES_DIR / "stage2_accuracy.csv", config.TABLES_DIR / "stage2_all_rounds_accuracy.csv"]
    for p in required_stage1 + required_stage2:
        if not p.exists():
            failures.append(f"Tabela obrigatória ausente: {p}")
    for stage in ["stage1", "stage2"]:
        for model in config.MODEL_NAMES:
            if not list(config.FIGURES_DIR.glob(f"{stage}_confusion_{model}*.png")):
                failures.append(f"Sem matriz de confusão para {stage}/{model}")
            if not list(config.FIGURES_DIR.glob(f"{stage}_learning_{model}*.png")):
                failures.append(f"Sem curva de aprendizado para {stage}/{model}")
    for table in required_stage1 + required_stage2:
        for row in _read_rows(table):
            for key, val in row.items():
                if key in {"Mean", "Std", "Max", "Min", "accuracy", "sensitivity", "specificity", "precision", "f1_score"}:
                    x = float(val)
                    if x < -1e-9 or x > 1 + 1e-9:
                        failures.append(f"Métrica fora de [0,1] em {table.name}: {key}={x}")
    for meta_name in ["stage1_confusion_totals.json", "stage2_confusion_totals.json"]:
        p = config.LOGS_DIR / meta_name
        if not p.exists():
            failures.append(f"Arquivo de totais de confusão ausente: {p}")
            continue
        records = json.loads(p.read_text(encoding="utf-8"))
        for rec in records:
            if int(rec["total"]) != int(rec["expected"]):
                failures.append(f"Total da matriz difere do teste em {rec['path']}: {rec['total']} != {rec['expected']}")
    if mode == "quick":
        notes.append("Check de execução quick: a execução atual terminou sem exceção até a validação.")
    else:
        notes.append("Check de execução quick: recomenda-se manter o log da execução quick anterior; a validação full verifica os artefatos atuais.")
    out = config.LOGS_DIR / "validation_summary.txt"
    with out.open("w", encoding="utf-8") as f:
        f.write("VALIDAÇÃO FINAL\n")
        f.write(f"Modo: {mode}\n")
        if failures:
            f.write("Status: FALHOU\n")
            for item in failures:
                f.write(f"- {item}\n")
        else:
            f.write("Status: OK\n")
            for item in notes:
                f.write(f"- {item}\n")
    return failures, out
