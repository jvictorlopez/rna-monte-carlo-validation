# Hiperparâmetros da Etapa 1

Modo executado: `full`. As escolhas priorizam reprodutibilidade, estabilidade numérica e custo compatível com Monte Carlo.

- Perceptron: lr=0.01, épocas=200, bias interno, parada por épocas máximas ou erro zero.
- ADALINE: lr=0.001, épocas=300, treinamento LMS em lote com saída linear e limiar bipolar na predição.
- MLP: camadas escondidas=[16, 8], lr=0.01, épocas=500, tanh nas camadas e MSE.
- RBF: centros=30, k-means com 50 iterações máximas, sigma médio pelas distâncias entre centros e saída por pseudo-inversa.
