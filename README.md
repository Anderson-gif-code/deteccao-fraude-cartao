# Detecção de fraude em transações de cartão de crédito

Projeto desenvolvido para o desafio de detecção de anomalias em transações. O notebook carrega dados reais de cartão de crédito, trata o desbalanceamento, treina e compara modelos e explica as decisões das previsões.

## Problema e desbalanceamento

A base contém transações comuns e fraudulentas. A variável `Class` vale `1` para fraude e `0` para transações normais. Normalmente, cerca de 99,8% das linhas são normais e apenas cerca de 0,17% são fraudes.

Nesse cenário, um modelo que prevê tudo como normal pode obter mais de 99% de acurácia e ainda assim não encontrar nenhuma fraude. Por isso, o projeto usa como medidas principais:

- **Recall da fraude:** fraudes reais que o modelo conseguiu encontrar.
- **Precisão da fraude:** entre as transações marcadas como fraude, quantas realmente eram fraudes.
- **F1 da fraude:** equilíbrio entre recall e precisão.

## Preparação dos dados

O notebook:

1. lê o arquivo diretamente pela URL fornecida no desafio;
2. cria `Amount_log` com `np.log1p(df["Amount"])`;
3. separa treino e teste com `stratify=y`;
4. padroniza as variáveis com `StandardScaler`;
5. mantém o conjunto de teste sem balanceamento artificial.

## Modelos comparados

O projeto compara uma regressão logística como baseline, Random Forest e XGBoost. Também compara:

- ausência de balanceamento;
- undersampling com `RandomUnderSampler`;
- oversampling com SMOTE;
- limiares de decisão a partir de 0,1 até 0,8;
- ajuste de hiperparâmetros do XGBoost com `GridSearchCV(scoring="recall")`.

As métricas da classe de fraude e as tabelas comparativas ficam salvas no notebook e também são exportadas para arquivos CSV na raiz do projeto.

## Limiar e explicabilidade

O limiar padrão de 0,5 é comparado com o limiar 0,3 pedido no desafio. O valor 0,3 é usado para aumentar o recall e observar quantas fraudes adicionais passam a ser detectadas, aceitando um maior número de falsos positivos.

A explicabilidade é feita com:

- importância nativa das variáveis do XGBoost;
- gráfico SHAP em barras;
- gráfico SHAP beeswarm.

Os gráficos são exportados na pasta `figuras/`.

## Mudanças em relação às aulas

Além do exemplo apresentado pela Expert, este projeto adicionou:

- tabelas comparativas em formato estruturado;
- teste de três estratégias de balanceamento;
- comparação objetiva de vários limiares;
- ajustes de XGBoost pelo recall;
- exportação dos gráficos e resultados;
- avaliação de SHAP em uma amostra de 500 transações do conjunto de teste.

## Arquivos

- `detecao_fraude.ipynb`: notebook completo com código e saídas.
- `detecção_de_anomalias_em_transações_python.py`: arquivo Python usado como referência no estudo.
- `comparacao_modelos.csv`: comparação dos modelos.
- `comparacao_balanceamento.csv`: comparação das técnicas de balanceamento.
- `comparacao_limiares.csv`: comparação dos limiares.
- `figuras/`: curvas ROC, precisão-recall, importância e SHAP.

## Como executar

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

O notebook baixa a base diretamente pela URL do TensorFlow. O arquivo CSV não deve ser enviado ao repositório.
