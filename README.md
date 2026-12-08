# 🫀 CardioRisk AI — Avaliação Comparativa de Risco Cardiovascular com Aprendizado de Máquina

Projeto final desenvolvido para a disciplina de **Inteligência Artificial** do curso de Tecnologia em Análise e Desenvolvimento de Sistemas — **IFPB Campus Esperança**.

## 👥 Equipe
* [**Mateus Miranda**](https://github.com/Mateus23-silva)
* [**Arthur Henrique**](https://github.com/4rthurhr)

---

## 🎯 Sobre o Projeto

As doenças cardiovasculares representam uma das principais causas de mortalidade no mundo, tornando a triagem precoce fundamental para priorização do atendimento clínico. O **CardioRisk AI** realiza um estudo comparativo entre cinco algoritmos de **Aprendizado de Máquina Supervisionado** aplicados ao conjunto de dados clínico *UCI Cleveland Heart Disease* e disponibiliza uma interface web interativa para simulação de avaliação de risco em tempo real.

### Principais Diferenciais Técnicos
- **Pipeline de pré-processamento completo (`ColumnTransformer`)**: imputação de valores ausentes, padronização (`StandardScaler`) para atributos numéricos e codificação *One-Hot* para variáveis categóricas nominais, respeitando fielmente o domínio original do dataset de Cleveland.
- **Avaliação comparativa rigorosa**: comparação de 5 classificadores distintos com **Validação Cruzada Estratificada (5-Fold)** e conjunto de teste estratificado (80/20).
- **Métricas voltadas ao contexto clínico**: Acurácia, Precisão, Sensibilidade (*Recall*), F1-Score e ROC-AUC.
- **Explicabilidade e artefatos científicos**: geração automática de gráficos em 300 DPI (comparativo de modelos, curvas ROC, matriz de confusão e importância de atributos por permutação) prontos para uso no artigo acadêmico (modelo SIMPIF/IFPB).
- **Interface web interativa (Gradio Blocks)**: formulário com rótulos clínicos legíveis, perfis de exemplo pré-carregados (baixo, moderado e alto risco), probabilidade estimada, destaque automático dos principais fatores de atenção e aba integrada com o painel de métricas e gráficos.

---

## 📊 Resultados Experimentais (Conjunto de Teste — 297 amostras válidas)

| Modelo | CV Acurácia (5-fold) | CV ROC-AUC (5-fold) | Acurácia | Precisão | Sensibilidade (Recall) | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF)** *(Selecionado)* | 81,45% | 0,8773 | **85,00%** | 88,00% | **78,57%** | **83,02%** | **0,9587** |
| **Regressão Logística** | 82,23% | 0,8938 | 85,00% | 88,00% | 78,57% | 83,02% | 0,9509 |
| **Random Forest** | 81,85% | 0,9014 | 81,67% | 84,00% | 75,00% | 79,25% | 0,9397 |
| **Gradient Boosting** | 75,92% | 0,8771 | 80,00% | 83,33% | 71,43% | 76,92% | 0,9074 |
| **Rede Neural (MLP)** | 71,63% | 0,7448 | 81,67% | 100,00% | 60,71% | 75,56% | 0,8471 |

> Os atributos com maior impacto na capacidade discriminativa (ROC-AUC) por importância de permutação foram: **Número de vasos principais coloridos**, **Teste de Tálio** e **Depressão do segmento ST**.

---

## 📂 Estrutura do Repositório

```text
cardiorisk-ai/
├── dados/
│   ├── processed.cleveland.data   # Dataset UCI Cleveland Heart Disease
│   └── dicionario_dados.md        # Dicionário clínico dos 13 atributos e perfis de teste
├── src/
│   ├── preprocessamento.py        # Carga, limpeza e ColumnTransformer
│   ├── treinamento.py             # Treino comparativo, CV 5-fold, métricas e gráficos
│   └── app.py                     # Interface web Gradio Blocks (Triagem + Painel de Métricas)
├── modelos/
│   └── melhor_modelo.joblib       # Pipeline vencedor serializado
├── resultados/
│   ├── comparativo_modelos.csv    # Tabela comparativa de métricas
│   ├── metricas_modelos.json      # Resumo completo do experimento
│   └── graficos/                  # Gráficos em alta resolução (300 DPI)
├── main.py                        # Ponto de entrada da aplicação
├── requirements.txt               # Dependências do projeto
└── README.md
```

---

## 🛠️ Tecnologias Utilizadas

* **Linguagem:** Python 3.12+
* **Ciência de Dados e ML:** Pandas, NumPy, Scikit-Learn, Joblib
* **Visualização:** Matplotlib, Seaborn
* **Interface Web:** Gradio

---

## 🚀 Como Executar Localmente

1. **Clone o repositório:**
   ```bash
   git clone https://github.com/Mateus23-silva/cardiorisk-ai.git
   cd cardiorisk-ai
   ```

2. **Crie e ative um ambiente virtual:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```

3. **Instale as dependências:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Execute a aplicação:**
   ```bash
   python main.py
   ```
   - Para forçar o retreinamento dos modelos e regerar os gráficos:
     ```bash
     python main.py --treinar
     ```
   - Para executar apenas o experimento (sem abrir o navegador):
     ```bash
     python main.py --somente-treinar
     ```

---

## ⚠️ Aviso

Este sistema tem finalidade exclusivamente acadêmica e educacional, servindo como apoio demonstrativo à triagem preliminar. Ele **não substitui** avaliação, exames ou diagnóstico conduzidos por profissionais de saúde.
