import argparse
import sys
from src import config
from src.utils import ensure_dirs
from src.experiments_spiral import run_stage1
from src.experiments_recfac import run_stage2
from src.report_generator import generate_report, validate_outputs


def main():
    parser = argparse.ArgumentParser(description="AV2 Redes Neurais Artificiais - NumPy puro")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--quick", action="store_true", help="Executa pipeline reduzido para validação rápida")
    group.add_argument("--full", action="store_true", help="Executa experimento completo")
    args = parser.parse_args()
    mode = "quick" if args.quick else "full"
    ensure_dirs()
    print(f"Iniciando execução em modo {mode}...")
    print("Etapa 1: spiral_d")
    run_stage1(mode)
    print("Etapa 2: RecFac")
    run_stage2(mode)
    report_path = generate_report(mode)
    failures, validation_path = validate_outputs(mode)
    print("\nArquivos principais gerados:")
    print(f"- Tabelas Etapa 1: {config.TABLES_DIR / 'stage1_accuracy.csv'}, {config.TABLES_DIR / 'stage1_sensitivity.csv'}, {config.TABLES_DIR / 'stage1_specificity.csv'}, {config.TABLES_DIR / 'stage1_precision.csv'}, {config.TABLES_DIR / 'stage1_f1_score.csv'}")
    print(f"- Tabela Etapa 2: {config.TABLES_DIR / 'stage2_accuracy.csv'}")
    print(f"- Figuras: {config.FIGURES_DIR}")
    print(f"- Relatório base: {report_path}")
    print(f"- Validação: {validation_path}")
    print("- Assunções: CSV spiral localizado como 'spiral_d (1).csv'; RecFac organizado por subpastas de classes; R=10 adotado na Etapa 2 por causa da inconsistência R=10/R=100 e do custo computacional dos modelos do zero.")
    if failures:
        print("\nFalhas de validação encontradas:")
        for failure in failures:
            print(f"- {failure}")
        return 1
    print("\nValidação concluída com sucesso.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
