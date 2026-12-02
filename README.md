# 🧠 Previsão de AVC com Machine Learning

Pipeline completo de classificação em Python para estimar o risco de **AVC (Acidente Vascular Cerebral)** a partir de dados clínicos, enfrentando um problema clássico: uma **base muito desbalanceada** (apenas 4,9% de casos positivos), onde a acurácia sozinha engana.

> **Principal aprendizado:** três dos cinco modelos testados chegaram a ~95% de acurácia, mas com **Recall ≈ 0** — eles apenas "chutavam" que ninguém teria AVC. O modelo escolhido (Regressão Logística com `class_weight='balanced'`) detectou **31 dos 38 pacientes com AVC** no conjunto de teste.

## 🎯 Objetivo

Prever se um paciente teve (ou tem risco de) AVC — problema de **classificação binária** (`stroke` = 0/1) — e justificar a escolha do modelo com métricas adequadas a dados desbalanceados.

## 📊 Dados

- **Stroke Prediction Dataset** (Kaggle, autor *fedesoriano*): 5.110 pacientes, 11 variáveis + alvo.
- Variáveis: sexo, idade, hipertensão, doença cardíaca, estado civil, tipo de trabalho, zona de residência, glicose média, IMC, hábito de fumo.
- Link: <https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset> (consulte os termos de uso na página do dataset).

## 🔬 Metodologia

1. Contextualização e carga dos dados
2. Tratamento: remoção do `id`; 201 valores ausentes de `bmi` preenchidos com a mediana; remoção de 1 registro raro (`gender = Other`); checagem de duplicatas
3. Análise exploratória gráfica
4. Separação **70% treino / 15% validação / 15% teste**
5. Treino de 5 algoritmos em `Pipeline` (pré-processamento embutido)
6. Comparação por Recall e ROC-AUC (não por acurácia)
7. Salvamento do melhor modelo com `joblib`

## 📈 Resultados

Validação:

| Modelo | Acurácia | Precisão | Recall | F1 | ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| **Regressão Logística** | 0,743 | 0,130 | **0,757** | 0,221 | **0,844** |
| Gradient Boosting | 0,949 | 0,000 | 0,000 | 0,000 | 0,834 |
| Random Forest | 0,950 | 0,000 | 0,000 | 0,000 | 0,811 |
| Árvore de Decisão | 0,731 | 0,128 | 0,784 | 0,220 | 0,804 |
| KNN | 0,953 | 1,000 | 0,027 | 0,053 | 0,800 |

Teste (dados nunca vistos), modelo escolhido: Acurácia 0,728 · Precisão 0,133 · **Recall 0,816** · F1 0,229 · **ROC-AUC 0,837**.

![Comparação dos modelos](reports/figuras/05_comparacao_modelos.png)
![Matriz de confusão e curva ROC](reports/figuras/06_matriz_roc.png)

## ⚠️ Limitações e próximos passos

- Precisão baixa (13%): muitos falsos positivos (202 no teste). Em triagem isso é um trade-off aceitável, mas pode ser melhorado com **ajuste do limiar de decisão** e calibração de probabilidades.
- Experimentar `SMOTE`/reamostragem, validação cruzada estratificada e busca de hiperparâmetros.
- Interpretabilidade (importância de variáveis, SHAP).
- Projeto **acadêmico**: não é ferramenta de diagnóstico.

## 🗂️ Estrutura

```
├── data/        # base original (CSV)
├── notebooks/   # notebook principal (executado, com gráficos)
├── src/         # mesmo pipeline em script .py
├── models/      # modelo treinado (modelo_avc.pkl)
├── reports/figuras/   # gráficos gerados
├── docs/        # apresentação (PPTX)
└── requirements.txt
```

## ▶️ Como executar

```bash
git clone https://github.com/[SEU-USUARIO]/previsao-avc-machine-learning.git
cd previsao-avc-machine-learning
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/projeto_avc_stroke.py            # roda o pipeline completo
# ou abra o notebook (a partir da pasta notebooks/):
cd notebooks && jupyter notebook projeto_avc_stroke.ipynb
```

> O arquivo `models/modelo_avc.pkl` depende da versão do scikit-learn usada ao salvar; rodar o script o recria na sua versão.

## 🛠️ Tecnologias

Python · pandas · NumPy · scikit-learn · matplotlib · seaborn · joblib · Jupyter

## 👤 Autoria

Desenvolvido por **[SEU NOME]** — [LinkedIn](https://www.linkedin.com/in/[SEU-PERFIL]).
