# Decisões metodológicas e limitações

1. Os cenários ordinal e nominal são hipóteses experimentais globais. Não significam que todas as variáveis sejam semanticamente ordinais ou nominais.
2. O mapeamento numérico das categorias SEER precisa ser confrontado com o dicionário de dados oficial antes da interpretação científica.
3. O MPG ordinal usa K-Means/Euclidiana e arredonda a interpolação sintética ao inteiro mais próximo. Esse arredondamento é uma variante operacional que deve ser relatada.
4. O MPG nominal usa K-Modes e distância de Hamming, sem interpretar os códigos como magnitudes.
5. O pool é formado por exemplos verdes e por uma fração `alpha` dos amarelos; vermelhos são excluídos.
6. A filtragem `Sobreposicao=0` compara candidatos com observações originais do conjunto de treino. A implementação não faz deduplicação global entre os sintéticos já aceitos.
7. A reamostragem ocorre dentro de cada fold de treino. O fold de teste nunca participa da geração sintética.
8. Classificadores recebem previsões de `predict()`; não há ajuste de limiar, `predict_proba` ou `decision_function`.
9. A codificação One-Hot nominal é ajustada dentro do pipeline de cada fold. KNN nominal usa distância de Hamming nos códigos originais.
10. O código é uma base experimental reproduzível, não uma validação científica dos valores de parâmetros. Faça piloto, testes e auditoria dos resultados antes de executar a campanha completa.
