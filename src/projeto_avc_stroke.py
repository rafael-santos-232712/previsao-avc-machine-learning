#!/usr/bin/env python
# coding: utf-8

# # Projeto de Análise de Dados e Machine Learning
# ## Previsão de AVC (Acidente Vascular Cerebral) — *Stroke Prediction*
# 
# **Disciplina:** Análise de Dados e ML
# **Base de dados:** Stroke Prediction Dataset (Kaggle — `fedesoriano/stroke-prediction-dataset`)
# **Ferramentas:** Python · pandas · scikit-learn · matplotlib · seaborn
# 
# Este notebook obedece à sequência de 7 etapas pedida no comando do trabalho:
# 
# | Passo | Etapa |
# |------|-------|
# | 0 | Contextualização do dataset |
# | 1 | Carregar o dataset (CSV) |
# | 2 | Tratamento de colunas e linhas inválidas |
# | 3 | Análise gráfica dos dados |
# | 4 | Separação em treino (70%), teste (15%) e validação (15%) |
# | 5 | Treinar diferentes algoritmos de IA |
# | 6 | Analisar as métricas dos algoritmos |
# | 7 | Implantar em produção |
# 

# ## Passo 0 — Contextualização do *dataset*
# 
# ### Objetivo
# O **Stroke Prediction Dataset** reúne informações clínicas e sociodemográficas de **5.110 pacientes** e tem como
# objetivo permitir **prever se um paciente sofreu (ou tem risco de sofrer) um AVC** a partir de características como
# idade, hipertensão, doença cardíaca, nível médio de glicose, índice de massa corporal (IMC) e hábito de fumo.
# 
# Trata-se de um problema de **classificação binária**: a variável-alvo `stroke` assume o valor **1** (o paciente teve AVC)
# ou **0** (não teve). É um problema de grande relevância em saúde pública, pois o AVC é uma das principais causas de
# morte e incapacidade no mundo, e a identificação precoce de pacientes de risco pode orientar ações preventivas.
# 
# Um ponto importante desta base é que ela é **desbalanceada**: apenas ~4,9% dos registros são casos positivos de AVC.
# Isso terá impacto direto na escolha e na interpretação das métricas (Passo 6).
# 
# ### Dicionário de dados (descrição das colunas)
# 
# | Coluna | Tipo | Descrição |
# |--------|------|-----------|
# | `id` | inteiro | Identificador único do paciente. **Não é preditivo** — será removido. |
# | `gender` | categórica | Sexo: `Male`, `Female` ou `Other`. |
# | `age` | numérica | Idade do paciente (em anos). |
# | `hypertension` | binária | 0 = não tem hipertensão; 1 = tem hipertensão. |
# | `heart_disease` | binária | 0 = não tem doença cardíaca; 1 = tem doença cardíaca. |
# | `ever_married` | categórica | Já foi casado(a): `Yes` / `No`. |
# | `work_type` | categórica | Tipo de trabalho: `Private`, `Self-employed`, `Govt_job`, `children`, `Never_worked`. |
# | `Residence_type` | categórica | Zona de residência: `Urban` / `Rural`. |
# | `avg_glucose_level` | numérica | Nível médio de glicose no sangue (mg/dL). |
# | `bmi` | numérica | Índice de massa corporal. **Contém valores ausentes (N/A).** |
# | `smoking_status` | categórica | Hábito de fumo: `never smoked`, `formerly smoked`, `smokes`, `Unknown`. |
# | `stroke` | binária | **Variável-alvo.** 1 = teve AVC; 0 = não teve. |
# 

# ## Passo 1 — Carregar o *dataset*
# 
# Usamos a biblioteca **pandas** para ler o arquivo CSV. O arquivo usa a string `N/A` para representar valores
# ausentes na coluna `bmi`; por isso informamos `na_values=['N/A']` para que o pandas os interprete corretamente como
# valores nulos (`NaN`).
# 

# In[1]:



# --- Caminhos do projeto (funciona de qualquer pasta onde o script for executado) ---
from pathlib import Path
RAIZ = Path(__file__).resolve().parent.parent
ARQ_DADOS = RAIZ / "data" / "healthcare-dataset-stroke-data.csv"
PASTA_FIGURAS = RAIZ / "reports" / "figuras"
ARQ_MODELO = RAIZ / "models" / "modelo_avc.pkl"
PASTA_FIGURAS.mkdir(parents=True, exist_ok=True)
ARQ_MODELO.parent.mkdir(parents=True, exist_ok=True)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option('display.max_columns', None)
sns.set_theme(style='whitegrid')
plt.rcParams['figure.dpi'] = 110
plt.rcParams['axes.titlesize'] = 12

# Carga do CSV (o "N/A" do arquivo é convertido em valor ausente)
df = pd.read_csv(ARQ_DADOS, na_values=['N/A'])

print('Dimensões (linhas, colunas):', df.shape)
df.head()


# In[2]:


# Visão geral dos tipos e da memória
df.info()


# ## Passo 2 — Tratamento de colunas e linhas inválidas
# 
# Nesta etapa verificamos e corrigimos os problemas dos dados. Encontramos quatro pontos de atenção:
# 
# 1. **Coluna `id`** — é apenas um identificador, não tem valor preditivo → **removida**.
# 2. **Valores ausentes em `bmi`** — cerca de 200 registros sem IMC → **preenchidos com a mediana** (robusta a valores extremos).
# 3. **Categoria rara `Other` em `gender`** — existe **apenas 1** registro → **removido**, por ser estatisticamente irrelevante e capaz de gerar ruído na codificação.
# 4. **Linhas duplicadas** — verificamos se existem.
# 
# Primeiro, o diagnóstico:
# 

# In[3]:


# Diagnóstico: valores ausentes por coluna
print('Valores ausentes por coluna:')
print(df.isnull().sum())

print('\nLinhas duplicadas:', df.duplicated().sum())

print('\nDistribuição de gênero:')
print(df['gender'].value_counts())


# In[4]:


# Estatísticas descritivas das variáveis numéricas (procurando valores impossíveis)
df.describe()


# Agora aplicamos o tratamento:

# In[5]:


df_limpo = df.copy()

# 1) Remover coluna identificadora (não preditiva)
df_limpo = df_limpo.drop(columns=['id'])

# 2) Remover a categoria rara 'Other' de gender (apenas 1 registro)
df_limpo = df_limpo[df_limpo['gender'] != 'Other'].copy()

# 3) Preencher valores ausentes de bmi com a MEDIANA
mediana_bmi = df_limpo['bmi'].median()
df_limpo['bmi'] = df_limpo['bmi'].fillna(mediana_bmi)
print(f'Mediana de bmi usada na imputação: {mediana_bmi:.1f}')

# 4) Remover eventuais duplicatas
antes = len(df_limpo)
df_limpo = df_limpo.drop_duplicates()
print(f'Duplicatas removidas: {antes - len(df_limpo)}')

# Verificação final
print('\nValores ausentes após tratamento:')
print(df_limpo.isnull().sum())
print('\nDimensões após tratamento:', df_limpo.shape)


# ## Passo 3 — Análise gráfica dos dados
# 
# Usamos **matplotlib** e **seaborn** para entender a distribuição das variáveis e sua relação com o AVC.
# Para facilitar a leitura, os gráficos usam **rótulos em português** (nomes das colunas, categorias e legendas
# traduzidos).
# 

# Primeiro criamos uma cópia dos dados **com os nomes e as categorias traduzidos**, usada apenas para os gráficos:

# In[6]:


# Cópia só para os gráficos, com rótulos amigáveis em português
df_graf = df_limpo.copy()

# Coluna de situação (em vez de 0/1)
df_graf['Situação'] = df_graf['stroke'].map({0: 'Não teve AVC', 1: 'Teve AVC'})

# Traduzir categorias para português
df_graf['Hipertensão']    = df_graf['hypertension'].map({0: 'Não', 1: 'Sim'})
df_graf['Doença cardíaca'] = df_graf['heart_disease'].map({0: 'Não', 1: 'Sim'})
df_graf['Já foi casado(a)'] = df_graf['ever_married'].map({'Yes': 'Sim', 'No': 'Não'})
df_graf['Hábito de fumo']  = df_graf['smoking_status'].map({
    'never smoked': 'Nunca fumou', 'formerly smoked': 'Ex-fumante',
    'smokes': 'Fuma', 'Unknown': 'Desconhecido'})

# Nomes amigáveis das colunas numéricas
nomes_num = {'age': 'Idade (anos)',
             'avg_glucose_level': 'Nível de glicose (mg/dL)',
             'bmi': 'IMC (índice de massa corporal)'}
print('Dados prontos para os gráficos.')


# ### 3.1 — Quantos pacientes tiveram AVC? (base desbalanceada)

# In[7]:


fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
cont = df_graf['Situação'].value_counts()[['Não teve AVC', 'Teve AVC']]

ax[0].bar(cont.index, cont.values, color=['#4C72B0', '#C44E52'])
ax[0].set_title('Quantidade de pacientes')
ax[0].set_ylabel('Número de pacientes')
for i, v in enumerate(cont.values):
    ax[0].text(i, v, str(v), ha='center', va='bottom', fontweight='bold')

ax[1].pie(cont.values, labels=cont.index, autopct='%1.1f%%',
          colors=['#4C72B0', '#C44E52'], startangle=90)
ax[1].set_title('Proporção (%)')
fig.suptitle('Poucos pacientes tiveram AVC — a base é desbalanceada', fontsize=13)
plt.tight_layout(); plt.savefig(PASTA_FIGURAS / '01_desbalanceamento.png', bbox_inches='tight'); plt.show()

print(f"Apenas {100*df_limpo['stroke'].mean():.2f}% dos pacientes tiveram AVC.")


# ### 3.2 — Idade, glicose e IMC: quem teve AVC é diferente?
# 
# Cada gráfico compara a distribuição de **quem teve AVC (vermelho)** com **quem não teve (azul)**.
# 

# In[8]:


fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, col in zip(axes, ['age', 'avg_glucose_level', 'bmi']):
    sns.kdeplot(data=df_graf, x=col, hue='Situação',
                hue_order=['Não teve AVC', 'Teve AVC'],
                fill=True, common_norm=False,
                palette=['#4C72B0', '#C44E52'], ax=ax)
    ax.set_title(nomes_num[col])
    ax.set_xlabel(nomes_num[col])
    ax.set_ylabel('Concentração de pacientes')
fig.suptitle('Distribuição por situação de AVC (vermelho = teve, azul = não teve)', fontsize=13)
plt.tight_layout(); plt.savefig(PASTA_FIGURAS / '02_numericas.png', bbox_inches='tight'); plt.show()


# > A **idade** é claramente o fator mais associado ao AVC: os casos positivos (vermelho) concentram-se em idades
# > mais avançadas. Nível de glicose e IMC também mostram diferença, porém mais sutil.

# ### 3.3 — Qual a chance de AVC em cada grupo?
# 
# As barras mostram o **percentual de pacientes que tiveram AVC** dentro de cada grupo.
# 

# In[9]:


grupos = ['Hipertensão', 'Doença cardíaca', 'Já foi casado(a)', 'Hábito de fumo']
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for ax, col in zip(axes.ravel(), grupos):
    # % de cada grupo que teve AVC
    taxa = df_graf.groupby(col)['stroke'].mean().sort_values() * 100
    barras = ax.bar(taxa.index, taxa.values, color='#C44E52')
    ax.set_title(f'Chance de AVC por: {col}')
    ax.set_ylabel('% que teve AVC')
    ax.tick_params(axis='x', rotation=15)
    for b, v in zip(barras, taxa.values):
        ax.text(b.get_x() + b.get_width()/2, v, f'{v:.1f}%',
                ha='center', va='bottom', fontsize=9)
fig.suptitle('Pacientes com hipertensão, doença cardíaca ou mais velhos têm maior chance de AVC', fontsize=13)
plt.tight_layout(); plt.savefig(PASTA_FIGURAS / '03_categoricas.png', bbox_inches='tight'); plt.show()


# ### 3.4 — O que anda junto? (mapa de correlação)
# 
# Valores perto de **+1** (azul-escuro) indicam que as variáveis crescem juntas; perto de **0**, sem relação.
# 

# In[10]:


# Renomeia as colunas para português só na hora de desenhar o mapa
corr = df_limpo[['age', 'avg_glucose_level', 'bmi', 'hypertension',
                 'heart_disease', 'stroke']].corr()
corr = corr.rename(index={'age': 'Idade', 'avg_glucose_level': 'Glicose', 'bmi': 'IMC',
                          'hypertension': 'Hipertensão', 'heart_disease': 'Doença cardíaca',
                          'stroke': 'AVC'},
                   columns={'age': 'Idade', 'avg_glucose_level': 'Glicose', 'bmi': 'IMC',
                            'hypertension': 'Hipertensão', 'heart_disease': 'Doença cardíaca',
                            'stroke': 'AVC'})
plt.figure(figsize=(7.5, 5.5))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            linewidths=.5, cbar_kws={'label': 'Força da relação'})
plt.title('Mapa de correlação entre as variáveis')
plt.tight_layout(); plt.savefig(PASTA_FIGURAS / '04_correlacao.png', bbox_inches='tight'); plt.show()


# ## Passo 4 — Separar treino (70%), teste (15%) e validação (15%)
# 
# Separamos primeiro as variáveis preditoras (`X`) da variável-alvo (`y`). Em seguida dividimos os dados em três
# conjuntos, mantendo a **proporção das classes** em cada um (`stratify=y`), o que é essencial numa base desbalanceada:
# 
# - **Treino:** 70% — usado para treinar os modelos.
# - **Validação:** 15% — usado para **comparar e escolher** o melhor modelo.
# - **Teste:** 15% — usado **apenas no final**, para estimar o desempenho real do modelo escolhido em dados nunca vistos.
# 
# A divisão é feita em dois passos: primeiro 70% / 30%; depois os 30% são divididos ao meio (15% / 15%).
# 

# In[11]:


from sklearn.model_selection import train_test_split

X = df_limpo.drop(columns=['stroke'])
y = df_limpo['stroke']

# 1º corte: 70% treino / 30% temporário
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y)

# 2º corte: divide o temporário em 15% validação / 15% teste
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

total = len(X)
print(f'Treino    : {len(X_train):5d} registros ({100*len(X_train)/total:.1f}%)')
print(f'Validação : {len(X_val):5d} registros ({100*len(X_val)/total:.1f}%)')
print(f'Teste     : {len(X_test):5d} registros ({100*len(X_test)/total:.1f}%)')

print('\nProporção de AVC preservada em cada conjunto:')
print(f'  Treino    : {100*y_train.mean():.2f}%')
print(f'  Validação : {100*y_val.mean():.2f}%')
print(f'  Teste     : {100*y_test.mean():.2f}%')


# ### Pré-processamento (codificação + escala)
# 
# As colunas categóricas precisam ser convertidas em números (**One-Hot Encoding**) e as numéricas padronizadas
# (**StandardScaler**). Usamos um `ColumnTransformer` dentro de um `Pipeline`, de modo que **todo o pré-processamento é
# aprendido apenas no treino** e reaplicado igualmente na validação e no teste — evitando vazamento de dados (*data leakage*).
# 

# In[12]:


from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

colunas_numericas = ['age', 'avg_glucose_level', 'bmi']
colunas_categoricas = ['gender', 'ever_married', 'work_type',
                       'Residence_type', 'smoking_status',
                       'hypertension', 'heart_disease']

preprocessador = ColumnTransformer(transformers=[
    ('num', StandardScaler(), colunas_numericas),
    ('cat', OneHotEncoder(handle_unknown='ignore'), colunas_categoricas),
])
print('Pré-processador configurado:')
print(' - StandardScaler nas numéricas:', colunas_numericas)
print(' - OneHotEncoder nas categóricas:', colunas_categoricas)


# ## Passo 5 — Treinar diferentes algoritmos de IA
# 
# Como o objetivo é **classificação**, treinamos e comparamos **cinco algoritmos** clássicos:
# 
# 1. **Regressão Logística** — modelo linear, referência (*baseline*).
# 2. **K-Vizinhos Mais Próximos (KNN)**.
# 3. **Árvore de Decisão**.
# 4. **Random Forest** (floresta de árvores).
# 5. **Gradient Boosting**.
# 
# Como a base é desbalanceada, usamos `class_weight='balanced'` nos modelos que suportam esse parâmetro — isso faz o
# algoritmo dar **mais peso à classe minoritária** (pacientes com AVC), melhorando a capacidade de detectá-los.
# Cada modelo é encapsulado num `Pipeline` junto com o pré-processamento.
# 

# In[13]:


from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

modelos = {
    'Regressão Logística': LogisticRegression(max_iter=1000, class_weight='balanced'),
    'KNN':                 KNeighborsClassifier(n_neighbors=15),
    'Árvore de Decisão':   DecisionTreeClassifier(max_depth=6, class_weight='balanced', random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=42),
    'Gradient Boosting':   GradientBoostingClassifier(random_state=42),
}

pipelines = {}
for nome, modelo in modelos.items():
    pipe = Pipeline(steps=[('prep', preprocessador), ('clf', modelo)])
    pipe.fit(X_train, y_train)          # treina somente com os dados de TREINO
    pipelines[nome] = pipe
    print(f'[OK] {nome} treinado.')


# ## Passo 6 — Analisar as métricas dos algoritmos
# 
# Numa base **desbalanceada**, a **acurácia sozinha engana**: um modelo que dissesse "ninguém tem AVC" acertaria ~95%
# dos casos e seria inútil. Por isso avaliamos várias métricas, dando destaque ao **Recall** (sensibilidade) da classe
# positiva e ao **ROC-AUC**:
# 
# - **Acurácia** — % de acertos totais.
# - **Precisão** — dos que o modelo previu como AVC, quantos realmente eram.
# - **Recall (Sensibilidade)** — dos que realmente tiveram AVC, quantos o modelo detectou. **É a métrica mais crítica aqui**: deixar de identificar um paciente de risco (falso negativo) é o erro mais grave.
# - **F1-Score** — média harmônica entre precisão e recall.
# - **ROC-AUC** — capacidade geral de separar as duas classes.
# 
# Comparamos os modelos no **conjunto de validação**:
# 

# In[14]:


from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay, roc_curve, classification_report)

linhas = []
for nome, pipe in pipelines.items():
    y_pred = pipe.predict(X_val)
    y_prob = pipe.predict_proba(X_val)[:, 1]
    linhas.append({
        'Modelo': nome,
        'Acurácia':  accuracy_score(y_val, y_pred),
        'Precisão':  precision_score(y_val, y_pred, zero_division=0),
        'Recall':    recall_score(y_val, y_pred),
        'F1-Score':  f1_score(y_val, y_pred),
        'ROC-AUC':   roc_auc_score(y_val, y_prob),
    })

resultados = pd.DataFrame(linhas).set_index('Modelo').round(3)
resultados.sort_values('ROC-AUC', ascending=False)


# ### Comparação visual dos modelos

# In[15]:


fig, ax = plt.subplots(figsize=(11, 5))
resultados[['Acurácia', 'Precisão', 'Recall', 'F1-Score', 'ROC-AUC']].plot(
    kind='bar', ax=ax)
ax.set_title('Comparação das métricas por modelo (dados de validação)')
ax.set_ylabel('Valor (0 a 1 — quanto maior, melhor)')
ax.set_xlabel('')
ax.set_ylim(0, 1)
ax.legend(loc='lower right', ncol=5, fontsize=9)
ax.tick_params(axis='x', rotation=15)
plt.tight_layout(); plt.savefig(PASTA_FIGURAS / '05_comparacao_modelos.png', bbox_inches='tight'); plt.show()


# ### Escolha do melhor modelo
# 
# Selecionamos automaticamente o modelo com **maior ROC-AUC** na validação (bom equilíbrio geral entre as classes).
# Em seguida, avaliamos esse modelo — **e somente ele** — no **conjunto de teste**, que não foi usado em nenhuma decisão.
# 

# In[16]:


melhor_nome = resultados['ROC-AUC'].idxmax()
melhor_modelo = pipelines[melhor_nome]
print(f'>>> Melhor modelo pela validação (ROC-AUC): {melhor_nome}\n')

# Avaliação FINAL no conjunto de teste
y_pred_test = melhor_modelo.predict(X_test)
y_prob_test = melhor_modelo.predict_proba(X_test)[:, 1]

print('Desempenho no CONJUNTO DE TESTE (dados nunca vistos):')
print(f"  Acurácia : {accuracy_score(y_test, y_pred_test):.3f}")
print(f"  Precisão : {precision_score(y_test, y_pred_test, zero_division=0):.3f}")
print(f"  Recall   : {recall_score(y_test, y_pred_test):.3f}")
print(f"  F1-Score : {f1_score(y_test, y_pred_test):.3f}")
print(f"  ROC-AUC  : {roc_auc_score(y_test, y_prob_test):.3f}")
print('\nRelatório de classificação:')
print(classification_report(y_test, y_pred_test, target_names=['Sem AVC', 'Com AVC']))


# ### Matriz de confusão e curva ROC (modelo escolhido, no teste)
# 
# A **matriz de confusão** mostra os acertos e erros: quantos pacientes o modelo classificou certo e errado em cada
# situação. A **curva ROC** mostra a capacidade de separar quem teve de quem não teve AVC (quanto mais perto do canto
# superior esquerdo, melhor).
# 

# In[17]:


fig, ax = plt.subplots(1, 2, figsize=(13, 5))

# Matriz de confusão
cm = confusion_matrix(y_test, y_pred_test)
disp = ConfusionMatrixDisplay(cm, display_labels=['Não teve AVC', 'Teve AVC'])
disp.plot(ax=ax[0], cmap='Blues', colorbar=False)
ax[0].set_title(f'Matriz de Confusão — {melhor_nome}')
ax[0].set_xlabel('O que o modelo previu')
ax[0].set_ylabel('O que era de verdade')

# Curva ROC
fpr, tpr, _ = roc_curve(y_test, y_prob_test)
auc = roc_auc_score(y_test, y_prob_test)
ax[1].plot(fpr, tpr, color='#C44E52', lw=2, label=f'Nosso modelo (AUC = {auc:.3f})')
ax[1].plot([0, 1], [0, 1], '--', color='gray', label='Chute aleatório')
ax[1].set_xlabel('Falsos alarmes (falsos positivos)')
ax[1].set_ylabel('Acertos em quem teve AVC (verdadeiros positivos)')
ax[1].set_title('Curva ROC'); ax[1].legend(loc='lower right')
plt.tight_layout(); plt.savefig(PASTA_FIGURAS / '06_matriz_roc.png', bbox_inches='tight'); plt.show()


# ## Passo 7 — Implantar em produção
# 
# "Colocar em produção" significa **salvar o modelo treinado** e disponibilizá-lo para gerar previsões sobre **novos
# pacientes**, sem precisar treinar tudo de novo. Como todo o pré-processamento está dentro do `Pipeline`, basta salvar
# um único arquivo (`.pkl`) com o `joblib`.
# 

# In[18]:


import joblib

# Salva o pipeline completo (pré-processamento + modelo)
joblib.dump(melhor_modelo, ARQ_MODELO)
print(f'Modelo "{melhor_nome}" salvo em modelo_avc.pkl')


# ### Simulando o uso em produção: prever um novo paciente
# 
# Carregamos o modelo salvo e fazemos a previsão para um paciente fictício. A saída inclui a **probabilidade de AVC**,
# que é mais útil na prática do que apenas o rótulo 0/1 (permite priorizar quem tem maior risco).
# 

# In[19]:


modelo_producao = joblib.load(ARQ_MODELO)

novo_paciente = pd.DataFrame([{
    'gender': 'Male',
    'age': 72,
    'hypertension': 1,
    'heart_disease': 1,
    'ever_married': 'Yes',
    'work_type': 'Private',
    'Residence_type': 'Urban',
    'avg_glucose_level': 210.5,
    'bmi': 32.4,
    'smoking_status': 'formerly smoked',
}])

prob = modelo_producao.predict_proba(novo_paciente)[0, 1]
pred = modelo_producao.predict(novo_paciente)[0]

print('Paciente de exemplo:')
print(novo_paciente.T)
print(f'\nProbabilidade estimada de AVC: {prob*100:.1f}%')
print('Classificação:', 'RISCO DE AVC (1)' if pred == 1 else 'Sem indício de AVC (0)')


# ### Como serviria numa aplicação real
# 
# Em um cenário real, o arquivo `modelo_avc.pkl` seria carregado por um **serviço web** (por exemplo, uma API em
# **Flask** ou **FastAPI**, ou um painel em **Streamlit**). O sistema receberia os dados de um novo paciente, chamaria
# `modelo.predict_proba(...)` e devolveria a probabilidade de risco para apoiar a decisão clínica.
# 
# Exemplo mínimo de API com **Flask** (arquivo `app.py`):
# 
# ```python
# from flask import Flask, request, jsonify
# import pandas as pd, joblib
# 
# app = Flask(__name__)
# modelo = joblib.load('modelo_avc.pkl')
# 
# @app.route('/prever', methods=['POST'])
# def prever():
#     dados = pd.DataFrame([request.get_json()])   # JSON com os campos do paciente
#     prob = float(modelo.predict_proba(dados)[0, 1])
#     return jsonify({'probabilidade_avc': round(prob, 4),
#                     'risco': bool(prob >= 0.5)})
# 
# if __name__ == '__main__':
#     app.run(port=5000)
# ```
# 
# Rodando `python app.py`, o modelo passa a responder em `http://localhost:5000/prever` a requisições POST com os dados
# do paciente em JSON.
# 

# ## Conclusão
# 
# Percorremos as sete etapas do projeto: contextualizamos a base, carregamos e **tratamos** os dados (remoção da coluna
# `id`, imputação de `bmi` pela mediana, remoção da categoria rara), exploramos graficamente os fatores associados ao
# AVC (com destaque para a **idade**), separamos os dados em **70% / 15% / 15%** de forma estratificada, treinamos
# **cinco algoritmos**, comparamos suas **métricas** dando prioridade ao **Recall** e ao **ROC-AUC** (adequados a bases
# desbalanceadas) e, por fim, **salvamos o melhor modelo** e demonstramos seu uso em produção.
# 
# O principal aprendizado do projeto é que, em problemas de saúde com classes desbalanceadas, **a acurácia não basta**:
# é preciso garantir que o modelo realmente **detecte os pacientes de risco**, ainda que ao custo de alguns alarmes falsos.
# 
