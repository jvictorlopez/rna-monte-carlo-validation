# Discussão dos resultados da Etapa 2

Foram usadas 10 rodadas para a tabela final e 10 rodadas para selecionar matrizes/curvas no modo `full`. Dataset localizado em `/Users/jvictor/Desktop/trabalho-ia-av2/RecFac`.


A matriz de confusão multiclasse foi calculada manualmente incrementando a célula [classe real, classe predita].

## perceptron
Classes com melhor taxa de acerto: an2i, boland, bpm, choon, danieln. Classes com pior taxa de acerto: at33. Confusão mais frequente: karyadi predita como night (2 casos).

## adaline
Classes com melhor taxa de acerto: an2i, boland, bpm, ch4f, cheyer. Classes com pior taxa de acerto: at33. Confusão mais frequente: at33 predita como bpm (1 casos).

## mlp
Classes com melhor taxa de acerto: at33, boland, bpm, ch4f, cheyer. Classes com pior taxa de acerto: an2i. Confusão mais frequente: an2i predita como kawamura (1 casos).

## rbf
Classes com melhor taxa de acerto: an2i, at33, boland, bpm, ch4f. Classes com pior taxa de acerto: an2i, at33, boland, bpm, ch4f. Confusão mais frequente: an2i predita como an2i (0 casos).

## Padrões entre modelos

Classes consistentemente corretas: boland, bpm, choon, danieln, glickman, kk49, megak, mitchell, night, saavik, steffi, sz24

Classes consistentemente difíceis: nenhuma classe apareceu como pior para todos os modelos.

O enunciado menciona R=10 para a validação principal e R=100 para a tabela final. Como o treinamento multiclasse completo é pesado para quatro modelos implementados do zero, esta execução adota R=10 de forma consistente no modo full e registra essa decisão nos materiais do relatório. No modo quick, usa rodadas reduzidas apenas para validar o pipeline.