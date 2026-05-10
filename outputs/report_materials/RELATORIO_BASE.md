# Título

Redes Neurais Artificiais aplicadas à classificação espiral e ao reconhecimento facial RecFac

# Resumo

Este relatório base foi gerado automaticamente a partir da execução `full`. Os resultados numéricos foram lidos dos arquivos CSV gerados, sem inserção manual de valores. Foram implementados Perceptron Simples, ADALINE, MLP e RBF apenas com NumPy e bibliotecas permitidas.

# Metodologia

As amostras foram organizadas nas linhas de `X`, isto é, `X.shape = (N, p)`. Essa convenção é equivalente à formulação `R^(p+1 x N)` do enunciado após transposição e inclusão do bias internamente nos modelos que usam bias explícito.

## Etapa 1 — Classificação bidimensional com spiral_d.csv

O arquivo `spiral_d (1).csv` foi carregado com NumPy, usando as duas primeiras colunas como atributos e a terceira como classe. As classes foram convertidas para o formato bipolar {-1, +1}; as divisões Monte Carlo usaram 80% treino e 20% teste, com normalização calculada no treino e aplicada ao teste.

## Etapa 2 — Reconhecimento facial com RecFac

As imagens foram lidas em escala de cinza com OpenCV, redimensionadas para 30x30, normalizadas para [0, 1] e achatadas para 900 atributos. Cada subpasta foi tratada como uma classe, e o alvo multiclasse foi codificado como one-hot bipolar.

# Resultados

## Resultados da Etapa 1

Resumo de acurácia: rbf obteve a maior média (0.9898). As demais métricas estão nas tabelas geradas e foram calculadas manualmente a partir das matrizes TP/TN/FP/FN.

Tabelas da Etapa 1:

- `outputs/tables/stage1_accuracy.csv`: resultados por rodada ou resumo estatístico da métrica indicada no nome do arquivo.

- `outputs/tables/stage1_all_rounds_metrics.csv`: resultados por rodada ou resumo estatístico da métrica indicada no nome do arquivo.

- `outputs/tables/stage1_f1_score.csv`: resultados por rodada ou resumo estatístico da métrica indicada no nome do arquivo.

- `outputs/tables/stage1_precision.csv`: resultados por rodada ou resumo estatístico da métrica indicada no nome do arquivo.

- `outputs/tables/stage1_sensitivity.csv`: resultados por rodada ou resumo estatístico da métrica indicada no nome do arquivo.

- `outputs/tables/stage1_specificity.csv`: resultados por rodada ou resumo estatístico da métrica indicada no nome do arquivo.

## Resultados da Etapa 2

Resumo de acurácia: mlp obteve a maior média (0.9695). A avaliação multiclasse usa matriz CxC implementada manualmente e acurácia como métrica principal.

Tabelas da Etapa 2:

- `outputs/tables/stage2_accuracy.csv`: acurácias por rodada ou resumo estatístico final.

- `outputs/tables/stage2_all_rounds_accuracy.csv`: acurácias por rodada ou resumo estatístico final.

Figuras geradas:

- `outputs/figures/stage1_boxplot_accuracy.png`: dispersão da métrica nas rodadas Monte Carlo.

- `outputs/figures/stage1_boxplot_f1_score.png`: dispersão da métrica nas rodadas Monte Carlo.

- `outputs/figures/stage1_boxplot_precision.png`: dispersão da métrica nas rodadas Monte Carlo.

- `outputs/figures/stage1_boxplot_sensitivity.png`: dispersão da métrica nas rodadas Monte Carlo.

- `outputs/figures/stage1_boxplot_specificity.png`: dispersão da métrica nas rodadas Monte Carlo.

- `outputs/figures/stage1_confusion_adaline_accuracy_best.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_adaline_accuracy_worst.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_adaline_f1_score_best.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_adaline_f1_score_worst.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_adaline_precision_best.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_adaline_precision_worst.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_adaline_sensitivity_best.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_adaline_sensitivity_worst.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_adaline_specificity_best.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_adaline_specificity_worst.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_mlp_accuracy_best.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_mlp_accuracy_worst.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_mlp_f1_score_best.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_mlp_f1_score_worst.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_mlp_precision_best.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_mlp_precision_worst.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_mlp_sensitivity_best.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_mlp_sensitivity_worst.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_mlp_specificity_best.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_mlp_specificity_worst.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_perceptron_accuracy_best.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_perceptron_accuracy_worst.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_perceptron_f1_score_best.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_perceptron_f1_score_worst.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_perceptron_precision_best.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_perceptron_precision_worst.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_perceptron_sensitivity_best.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_perceptron_sensitivity_worst.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_perceptron_specificity_best.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_perceptron_specificity_worst.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_rbf_accuracy_best.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_rbf_accuracy_worst.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_rbf_f1_score_best.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_rbf_f1_score_worst.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_rbf_precision_best.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_rbf_precision_worst.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_rbf_sensitivity_best.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_rbf_sensitivity_worst.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_rbf_specificity_best.png`: matriz de confusão.

- `outputs/figures/stage1_confusion_rbf_specificity_worst.png`: matriz de confusão.

- `outputs/figures/stage1_learning_adaline_accuracy_best.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_adaline_accuracy_worst.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_adaline_f1_score_best.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_adaline_f1_score_worst.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_adaline_precision_best.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_adaline_precision_worst.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_adaline_sensitivity_best.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_adaline_sensitivity_worst.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_adaline_specificity_best.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_adaline_specificity_worst.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_mlp_accuracy_best.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_mlp_accuracy_worst.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_mlp_f1_score_best.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_mlp_f1_score_worst.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_mlp_precision_best.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_mlp_precision_worst.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_mlp_sensitivity_best.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_mlp_sensitivity_worst.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_mlp_specificity_best.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_mlp_specificity_worst.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_perceptron_accuracy_best.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_perceptron_accuracy_worst.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_perceptron_f1_score_best.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_perceptron_f1_score_worst.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_perceptron_precision_best.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_perceptron_precision_worst.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_perceptron_sensitivity_best.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_perceptron_sensitivity_worst.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_perceptron_specificity_best.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_perceptron_specificity_worst.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_rbf_accuracy_best.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_rbf_accuracy_worst.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_rbf_f1_score_best.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_rbf_f1_score_worst.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_rbf_precision_best.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_rbf_precision_worst.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_rbf_sensitivity_best.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_rbf_sensitivity_worst.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_rbf_specificity_best.png`: curva de aprendizado.

- `outputs/figures/stage1_learning_rbf_specificity_worst.png`: curva de aprendizado.

- `outputs/figures/stage1_spiral_scatter.png`: distribuição inicial dos dados.

- `outputs/figures/stage1_under_over_boundary_mlp_good.png`: fronteira de decisão bidimensional.

- `outputs/figures/stage1_under_over_boundary_mlp_overfit.png`: fronteira de decisão bidimensional.

- `outputs/figures/stage1_under_over_boundary_mlp_underfit.png`: fronteira de decisão bidimensional.

- `outputs/figures/stage1_under_over_boundary_rbf_good.png`: fronteira de decisão bidimensional.

- `outputs/figures/stage1_under_over_boundary_rbf_overfit.png`: fronteira de decisão bidimensional.

- `outputs/figures/stage1_under_over_boundary_rbf_underfit.png`: fronteira de decisão bidimensional.

- `outputs/figures/stage1_under_over_confusion_mlp_good.png`: matriz de confusão.

- `outputs/figures/stage1_under_over_confusion_mlp_overfit.png`: matriz de confusão.

- `outputs/figures/stage1_under_over_confusion_mlp_underfit.png`: matriz de confusão.

- `outputs/figures/stage1_under_over_confusion_rbf_good.png`: matriz de confusão.

- `outputs/figures/stage1_under_over_confusion_rbf_overfit.png`: matriz de confusão.

- `outputs/figures/stage1_under_over_confusion_rbf_underfit.png`: matriz de confusão.

- `outputs/figures/stage1_under_over_learning_mlp_good.png`: curva de aprendizado.

- `outputs/figures/stage1_under_over_learning_mlp_overfit.png`: curva de aprendizado.

- `outputs/figures/stage1_under_over_learning_mlp_underfit.png`: curva de aprendizado.

- `outputs/figures/stage1_under_over_learning_rbf_good.png`: curva de aprendizado.

- `outputs/figures/stage1_under_over_learning_rbf_overfit.png`: curva de aprendizado.

- `outputs/figures/stage1_under_over_learning_rbf_underfit.png`: curva de aprendizado.

- `outputs/figures/stage2_boxplot_accuracy.png`: dispersão da métrica nas rodadas Monte Carlo.

- `outputs/figures/stage2_confusion_adaline_best.png`: matriz de confusão.

- `outputs/figures/stage2_confusion_adaline_worst.png`: matriz de confusão.

- `outputs/figures/stage2_confusion_mlp_best.png`: matriz de confusão.

- `outputs/figures/stage2_confusion_mlp_worst.png`: matriz de confusão.

- `outputs/figures/stage2_confusion_perceptron_best.png`: matriz de confusão.

- `outputs/figures/stage2_confusion_perceptron_worst.png`: matriz de confusão.

- `outputs/figures/stage2_confusion_rbf_best.png`: matriz de confusão.

- `outputs/figures/stage2_confusion_rbf_worst.png`: matriz de confusão.

- `outputs/figures/stage2_learning_adaline_best.png`: curva de aprendizado.

- `outputs/figures/stage2_learning_adaline_worst.png`: curva de aprendizado.

- `outputs/figures/stage2_learning_mlp_best.png`: curva de aprendizado.

- `outputs/figures/stage2_learning_mlp_worst.png`: curva de aprendizado.

- `outputs/figures/stage2_learning_perceptron_best.png`: curva de aprendizado.

- `outputs/figures/stage2_learning_perceptron_worst.png`: curva de aprendizado.

- `outputs/figures/stage2_learning_rbf_best.png`: curva de aprendizado.

- `outputs/figures/stage2_learning_rbf_worst.png`: curva de aprendizado.

- `outputs/figures/stage2_recfac_samples.png`: montagem de exemplos da RecFac.

Hiperparâmetros e underfitting/overfitting:

- `outputs/report_materials/hyperparameters_stage1.md`: escolhas de taxa de aprendizagem, épocas, camadas e centros.

- `outputs/report_materials/stage1_underfit_overfit_discussion.md`: comparação entre topologias subdimensionadas, intermediárias e superdimensionadas para MLP e RBF.

- `outputs/report_materials/stage2_results_discussion.md`: análise das classes mais acertadas, mais confundidas e nota sobre a inconsistência R=10 versus R=100 no enunciado.

# Conclusões

Os quatro modelos foram implementados do zero e avaliados nos dois problemas. A Etapa 1 permite comparar comportamento de classificadores lineares e não lineares em dados espirais; a Etapa 2 avalia a extensão multiclasse no reconhecimento facial. Para o artigo final, recomenda-se copiar os valores diretamente dos CSVs gerados e selecionar as figuras mais relevantes conforme a discussão.
