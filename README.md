# Projeto MPG — experimentos com a base SEER

Este projeto organiza experimentos comparativos para duas hipóteses de representação dos atributos:

- **Cenário ordinal:** atributos tratados como níveis ordenados; comparação entre dados originais, SMOTE e MPG-SMOTE.
- **Cenário nominal:** atributos tratados como categorias sem ordem; comparação entre dados originais, SMOTEN e MPG-SMOTEN.

O projeto inclui 17 classificadores, validação cruzada estratificada e saída separada por arquivo de configuração.

> **Importante:** tratar todas as variáveis como ordinais ou todas como nominais é uma decisão experimental de análise de sensibilidade. Não é uma afirmação de que a semântica real de cada atributo seja essa. Antes de interpretar os resultados, confira o dicionário SEER e os códigos usados no CSV.

## 1. Estrutura de diretórios

```text
projeto_mpg/
├── run_MPG.py
├── requirements.txt
├── README.md
├── parametros/
│   ├── ordinal/
│   │   ├── param_01_referencia.py
│   │   ├── param_02_conservadora.py
│   │   └── param_03_exploratoria.py
│   └── nominal/
│       ├── param_01_referencia.py
│       ├── param_02_conservadora.py
│       └── param_03_exploratoria.py
├── listas/
│   ├── ordinal/
│   │   ├── experimentos.txt
│   │   └── experimentos_piloto.txt
│   └── nominal/
│       ├── experimentos.txt
│       └── experimentos_piloto.txt
├── dados/
│   └── seer.csv                 # inserir o CSV aqui, se desejar
├── mpg/
│   ├── config.py
│   ├── data.py
│   ├── resampling.py
│   ├── classifiers.py
│   ├── metrics.py
│   └── experiment.py
├── tests/
├── docs/
├── logs/
└── resultados/
```

Os diretórios `dados`, `logs` e `resultados` contêm arquivos de orientação para que permaneçam presentes mesmo vazios.

## 2. Preparação do ambiente virtual (VENV)

Ative o VENV já existente e, na raiz `projeto_mpg`, execute:

### Windows (PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux / macOS

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Se o ambiente virtual tiver outro nome ou localização, ajuste somente o comando de ativação. O arquivo `requirements.txt` lista as bibliotecas usadas pelo projeto. XGBoost, LightGBM e CatBoost são dependências opcionais no sentido de que o programa registra aviso e ignora o classificador correspondente se a importação falhar; para executar os 17 classificadores, instale todas as dependências listadas.

## 3. Dados e construção do alvo

O programa procura `dados/seer.csv`. Se o arquivo não existir, tenta baixar a URL definida em `mpg/data.py`.

O alvo binário é construído assim:

- `target = 1` se metástase no fígado **ou** no pulmão for `Yes`;
- `target = 0` se ambas as colunas forem `No`;
- observações com informação ausente em uma das duas colunas, sem evidência positiva na outra, são excluídas.

As duas colunas de metástase são removidas das features para evitar usar diretamente a informação que define o alvo. As demais features precisam estar numéricas e sem valores ausentes. O programa interrompe a execução se encontrar NaN nas features; não faz imputação silenciosa.

## 4. Como executar

Os cenários ordinal e nominal possuem listas e arquivos de parâmetros independentes. Execute o piloto de cada cenário separadamente.

### Piloto ordinal

```bash
python run_MPG.py listas/ordinal/experimentos_piloto.txt
```

### Piloto nominal

```bash
python run_MPG.py listas/nominal/experimentos_piloto.txt
```

### Execução completa ordinal

```bash
python run_MPG.py listas/ordinal/experimentos.txt
```

### Execução completa nominal

```bash
python run_MPG.py listas/nominal/experimentos.txt
```

Para indicar um CSV local em outro caminho, acrescente `--dados caminho/para/seer.csv` ao comando. O argumento `--somente` continua disponível, mas deixa de ser necessário quando a lista já identifica o cenário.

Cada arquivo de parâmetros gera uma pasta independente em `resultados/`. Os identificadores também distinguem o cenário, por exemplo:

```text
resultados/
├── param_01_referencia_ordinal_<data_hora>/
└── param_01_referencia_nominal_<data_hora>/
```

Cada pasta contém os CSVs por fold e resumido, a configuração JSON, o manifesto, o log e uma cópia do arquivo `.py` utilizado. Uma nova execução cria outra pasta, sem sobrescrever os resultados anteriores.

## 5. Arquivos de configuração

Cada arquivo `.py` em `parametros/ordinal/` ou `parametros/nominal/` declara um dicionário `CONFIG` exclusivo daquele cenário. As listas correspondentes em `listas/ordinal/` e `listas/nominal/` indicam quais configurações serão executadas, uma por linha. Linhas vazias e linhas iniciadas por `#` são ignoradas.

Os caminhos relativos dentro da lista são resolvidos em relação à pasta do próprio arquivo `.txt`. As listas ordinais apontam somente para configurações ordinais; as nominais apontam somente para configurações nominais.

**Atenção à segurança:** arquivos de configuração `.py` são código Python e são executados durante a importação. Execute apenas configurações que você mesmo criou ou cuja origem seja confiável.

## 6. Explicação didática dos parâmetros MPG

Os parâmetros abaixo controlam a formação de perfis da classe majoritária, a seleção das sementes minoritárias e a geração de observações sintéticas.

### 6.1 `Sobreposicao`

Controla se o candidato sintético pode coincidir com uma observação original do conjunto de treino:

- `0`: rejeita candidato idêntico a qualquer linha original de `X_train`;
- `1`: permite essa coincidência.

Na implementação atual, a comparação é feita contra os dados originais do fold de treino. Não há uma etapa adicional que elimine duplicatas entre os próprios sintéticos já aceitos. Esse comportamento deve ser considerado ao interpretar a opção.

### 6.2 `K`

Número máximo de grupos/perfis construídos a partir da classe majoritária.

- No cenário ordinal, os grupos são obtidos por **K-Means**, com distância Euclidiana.
- No cenário nominal, são obtidos por **K-Modes**, que agrupa categorias por dissimilaridade de matching.

O número efetivo de grupos é reduzido automaticamente se houver menos observações majoritárias que `K`. Valores maiores criam perfis mais específicos, mas podem produzir grupos pequenos ou instáveis. Valores menores produzem perfis mais gerais.

### 6.3 `kmeans_n_init`

Número de inicializações independentes do algoritmo de agrupamento. O melhor resultado segundo a função objetivo do algoritmo é retido. Aumentar esse valor pode melhorar a estabilidade, ao custo de tempo.

O nome foi mantido por compatibilidade e clareza com o parâmetro do K-Means; no cenário nominal, o valor também controla o número de inicializações do K-Modes (`n_init`).

### 6.4 `kmeans_max_iter`

Número máximo de iterações por inicialização do algoritmo de agrupamento. Um limite maior permite mais atualizações, mas aumenta o custo computacional. O algoritmo pode convergir antes do limite.

### 6.5 `gamma_V` e `gamma_A`

Limiares usados para classificar cada observação minoritária em três grupos, conforme a similaridade com o perfil majoritário mais próximo.

- **Verde:** escore menor que `gamma_V`;
- **Amarelo:** escore maior ou igual a `gamma_V` e menor que `gamma_A`;
- **Vermelho:** escore maior ou igual a `gamma_A`.

O escore é a média das frequências relativas dos valores observados para os atributos no perfil selecionado. Assim, escores altos indicam que os valores da observação minoritária são frequentes naquele perfil majoritário.

É necessário manter `gamma_V <= gamma_A`. Se os limiares forem muito permissivos, mais observações podem ser classificadas como verdes/amarelas; se forem restritivos, o pool pode ficar pequeno ou vazio.

### 6.6 `alpha`

Fração das observações amarelas que será incluída no pool de sementes. Por exemplo, `alpha = 0.60` seleciona aleatoriamente 60% das observações amarelas.

- `alpha = 0`: nenhuma amarela entra no pool;
- `alpha = 1`: todas as amarelas entram;
- valores intermediários fazem uma seleção aleatória.

As observações verdes são incluídas integralmente e as vermelhas são excluídas. Se o pool resultante tiver menos de duas observações, o programa interrompe aquele experimento porque não há vizinho distinto para gerar sintéticos.

### 6.7 `peso_verde` e `peso_amarelo`

Controlam a probabilidade de uma semente ser escolhida dentro do pool:

- `peso_verde`: peso de cada observação verde;
- `peso_amarelo`: peso de cada observação amarela selecionada.

Exemplo: pesos 2 e 1 fazem uma observação verde ter o dobro do peso de uma amarela na seleção, sem significar que ela será escolhida exatamente duas vezes mais em uma amostra pequena. Os pesos são convertidos em probabilidades normalizadas.

Os pesos devem ser não negativos e pelo menos um deles deve ser positivo.

### 6.8 `k_neighbors`

Número máximo de vizinhos considerados para escolher o parceiro de uma semente.

- No ordinal, os vizinhos são identificados pela distância Euclidiana.
- No nominal, usa-se distância de Hamming.

A própria semente é removida da lista de vizinhos antes da escolha. Se o pool for pequeno, o número efetivo de vizinhos é reduzido automaticamente.

### 6.9 `rho`

Controla a quantidade-alvo de observações sintéticas. A meta é calculada por:

\[
N_{sint} = \left\lfloor \rho\,(N_{maj}-N_{min}) \right\rfloor
\]

em que `N_maj` e `N_min` são as quantidades de observações majoritárias e minoritárias no conjunto de treino do fold.

- `rho = 0`: não solicita sintéticos;
- `rho = 1`: solicita, em princípio, quantidade suficiente para igualar as classes;
- `rho` entre 0 e 1: solicita uma parcela da diferença;
- `rho > 1`: solicita mais sintéticos que a diferença entre as classes.

A quantidade efetivamente gerada pode ser menor que a meta por causa dos filtros e do limite de tentativas.

### 6.10 `beta`

Fator que limita o número de tentativas para gerar sintéticos. O limite básico é `beta × meta`; quando `Sobreposicao=0`, a implementação dobra esse limite para compensar rejeições adicionais.

Valores maiores dão mais oportunidades de encontrar candidatos aceitos, mas aumentam o tempo. Mesmo com `beta` alto, não há garantia de atingir a meta.

### 6.11 `percentil_p`

Percentil usado para estimar o limiar de aceitação de cada perfil majoritário no componente PCF. O programa calcula os escores das observações majoritárias dentro do perfil e usa o percentil especificado.

Por exemplo, `percentil_p = 75` usa o 75º percentil. Percentis maiores tendem a produzir limiares maiores, mas a regra final também considera `tau_min`.

### 6.12 `tau_min`

Valor mínimo permitido para o limiar PCF de cada perfil:

\[
\tau_k = \max(Q_p(S_k), \tau_{min})
\]

onde `Q_p(S_k)` é o percentil escolhido dos escores do perfil `k`.

Um `tau_min` maior pode tornar a aceitação mais permissiva, pois o candidato é aceito quando sua similaridade máxima ao perfil mais próximo fica **abaixo** do limiar. A interpretação deve ser feita em conjunto com a regra de aceitação implementada e não isoladamente.

### 6.13 `n_splits`

Número de folds da validação cruzada estratificada. Com `n_splits=10`, os dados são divididos em dez partes, preservando aproximadamente a proporção das classes em cada fold.

A reamostragem é realizada exclusivamente no conjunto de treino de cada fold. O fold de teste permanece intocado, evitando vazamento de dados. A classe minoritária precisa ter pelo menos `n_splits` observações.

### 6.14 `random_state`

Semente aleatória usada para tornar reproduzíveis as partições, os agrupamentos, as seleções aleatórias e os classificadores que oferecem esse parâmetro. Reprodutibilidade também depende das versões das bibliotecas, do sistema e do hardware.

## 7. Estratégias comparadas

| Cenário | Estratégia | Descrição |
|---|---|---|
| Ordinal | `original` | Sem reamostragem |
| Ordinal | `smote` | SMOTE convencional |
| Ordinal | `mpg_smote` | MPG com interpolação ordinal |
| Nominal | `original` | Sem reamostragem |
| Nominal | `smoten` | SMOTEN convencional |
| Nominal | `mpg_smoten` | MPG com geração categórica |

No MPG-SMOTE, a interpolação é arredondada para o inteiro mais próximo, pois o experimento supõe atributos codificados como níveis discretos. Isso deve ser relatado como uma escolha da implementação; não é idêntico à interpolação contínua padrão do SMOTE.

No MPG-SMOTEN, cada atributo sintético assume o valor observado na semente ou no vizinho. Não se calculam médias de códigos categóricos.

## 8. Classificadores

A lista contempla:

`LR`, `SGD`, `KNN`, `SVM`, `DT`, `RF`, `ET`, `GB`, `ADA`, `HGB`, `XGB`, `LGBM`, `CAT`, `NB`, `QDA`, `LDA` e `MLP`.

- Para a maioria dos classificadores nominais, One-Hot Encoding é ajustado dentro do pipeline de cada fold.
- KNN nominal utiliza distância de Hamming diretamente nos códigos categóricos.
- No cenário ordinal, os códigos numéricos são usados como níveis e os modelos sensíveis à escala recebem padronização.
- `NB` usa Gaussian Naive Bayes no cenário ordinal e Categorical Naive Bayes no nominal.
- XGBoost, LightGBM e CatBoost dependem das bibliotecas correspondentes.

Os parâmetros dos classificadores estão definidos no código, não nos arquivos MPG. Isso mantém a configuração dos algoritmos separada dos parâmetros de geração sintética.

## 9. Previsão e métricas

A decisão de classe é obtida exclusivamente por:

```python
predictions = model.predict(X_test)
```

Não são usados `predict_proba`, `decision_function` nem otimização de limiar. Cada algoritmo utiliza sua regra padrão de decisão.

Métricas calculadas:

- Recall;
- Precision;
- F1;
- Specificity;
- Accuracy;
- Balanced Accuracy;
- MCC (Matthews Correlation Coefficient).

Em problemas desbalanceados, Accuracy isolada pode ser enganosa; examine em conjunto Recall, Specificity, Balanced Accuracy e MCC. ROC AUC e PR AUC não são calculadas porque esta versão deliberadamente não usa escores contínuos/probabilidades.

## 10. Arquivos de saída

- `resultados_por_fold.csv`: uma linha por fold, estratégia e classificador;
- `resultados_resumidos.csv`: média e desvio-padrão das métricas entre folds;
- `configuracao.json`: cópia legível dos parâmetros executados;
- arquivo `.py`: cópia da configuração original;
- `manifesto.json`: metadados da execução, dados e cenários;
- `execucao.log`: mensagens e avisos.

## 11. Testes e piloto

Na raiz do projeto:

```bash
pytest -q
```

Antes da execução integral, recomenda-se:
1. executar apenas um arquivo de configuração;
2. reduzir temporariamente a lista de classificadores a dois ou três;
3. usar `n_splits=3` apenas no piloto;
4. verificar manualmente a quantidade de sintéticos e as métricas;
5. só então iniciar a campanha completa.

O piloto não deve ser misturado com os resultados científicos finais sem identificação explícita.

## 12. Limitações importantes para a pesquisa

- O cenário ordinal global pode impor distâncias e intervalos artificiais entre códigos.
- O cenário nominal global ignora possíveis relações de ordem reais.
- K-Means é sensível à escala e às amplitudes numéricas; recomenda-se avaliar uma normalização consistente como estudo adicional, sem alterar silenciosamente o método.
- A codificação numérica de cada coluna precisa ser documentada e validada contra o dicionário SEER.
- O arredondamento do MPG-SMOTE é uma variante operacional.
- O SMOTEN exige dados categóricos; por isso, o cenário nominal mantém os códigos inteiros originais antes da codificação destinada ao classificador.
- A configuração exploratória e a conservadora são exemplos para iniciar uma análise de sensibilidade, não parâmetros comprovadamente ótimos.
- A execução com 17 classificadores, 3 estratégias por cenário, 10 folds e várias configurações pode ser computacionalmente custosa.
- A implementação deve ser submetida a revisão e testes adicionais antes de ser considerada uma implementação validada para publicação.


## Compatibilidade dos nomes das features com o XGBoost

Na leitura do `seer.csv`, o programa mantém os nomes originais das colunas de metástase para construir o alvo. Em seguida, normaliza somente os nomes das features, substituindo caracteres que o XGBoost não aceita (por exemplo, `<`, `[` e `]`). Os valores das colunas não são modificados. O mapeamento entre nomes originais e nomes normalizados é registrado em `manifesto.json` de cada execução.

### Compatibilidade dos nomes das features

Na leitura do CSV, os nomes das features são normalizados para conter somente
letras ASCII, números e sublinhado (`_`). Essa regra conservadora evita caracteres
que podem ser rejeitados pelo XGBoost e pelo LightGBM. Os valores das colunas
permanecem inalterados, e o programa registra o mapeamento entre nomes originais
e nomes normalizados no manifesto da execução.
