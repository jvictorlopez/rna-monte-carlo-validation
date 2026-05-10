# AV2 - Redes Neurais Artificiais

Projeto completo em NumPy puro para a prática AV2:

- Etapa 1: classificação binária do `spiral_d (1).csv`.
- Etapa 2: reconhecimento facial multiclasse com `RecFac/`.

## Dependências

```bash
pip install numpy matplotlib seaborn opencv-python
```

Somente foram usadas bibliotecas permitidas: NumPy, Matplotlib, Seaborn, OpenCV e biblioteca padrão do Python.

## Execução

```bash
python main.py --quick
python main.py --full
```

## Resultados

Os resultados já gerados ficam em:

- `outputs/tables/`: métricas e tabelas finais.
- `outputs/figures/`: gráficos, matrizes de confusão e curvas de aprendizado.
- `outputs/report_materials/RELATORIO_BASE.md`: base em Markdown para montar o artigo.
- `outputs/logs/validation_summary.txt`: validação automática da execução.

## Modelos

Todos foram implementados do zero: Perceptron Simples, ADALINE, MLP com backpropagation manual e RBF com k-means manual.
