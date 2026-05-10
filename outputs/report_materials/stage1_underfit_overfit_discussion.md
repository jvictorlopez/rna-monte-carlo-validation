# Discussão de underfitting e overfitting — Etapa 1

## mlp_underfit

Métricas: accuracy=0.7571, sensitivity=0.8557, specificity=0.5063, precision=0.8152, f1_score=0.8350.

A configuração é propositalmente pequena e tende a ter alta tendência, com fronteiras pouco flexíveis.

## mlp_good

Métricas: accuracy=0.8143, sensitivity=0.9353, specificity=0.5063, precision=0.8282, f1_score=0.8785.

A configuração intermediária busca equilibrar flexibilidade e generalização para o conjunto espiral.

## mlp_overfit

Métricas: accuracy=0.7786, sensitivity=0.8856, specificity=0.5063, precision=0.8203, f1_score=0.8517.

A configuração é propositalmente grande e pode ajustar detalhes do treino, aumentando variância em novas divisões.

## rbf_underfit

Métricas: accuracy=0.8571, sensitivity=0.9701, specificity=0.5696, precision=0.8515, f1_score=0.9070.

A configuração é propositalmente pequena e tende a ter alta tendência, com fronteiras pouco flexíveis.

## rbf_good

Métricas: accuracy=0.9929, sensitivity=0.9950, specificity=0.9873, precision=0.9950, f1_score=0.9950.

A configuração intermediária busca equilibrar flexibilidade e generalização para o conjunto espiral.

## rbf_overfit

Métricas: accuracy=1.0000, sensitivity=1.0000, specificity=1.0000, precision=1.0000, f1_score=1.0000.

A configuração é propositalmente grande e pode ajustar detalhes do treino, aumentando variância em novas divisões.
