"""Treinamento comparativo, validação cruzada e geração de gráficos científicos."""

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.preprocessamento import ROTULOS_ATRIBUTOS, carregar_dados, criar_preprocessador

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RAIZ_PROJETO = Path(__file__).resolve().parent.parent
PASTA_MODELOS = RAIZ_PROJETO / "modelos"
PASTA_RESULTADOS = RAIZ_PROJETO / "resultados"
PASTA_GRAFICOS = PASTA_RESULTADOS / "graficos"
CAMINHO_MELHOR_MODELO = PASTA_MODELOS / "melhor_modelo.joblib"
CAMINHO_METRICAS_JSON = PASTA_RESULTADOS / "metricas_modelos.json"
CAMINHO_METRICAS_CSV = PASTA_RESULTADOS / "comparativo_modelos.csv"

SEED = 42


def definir_modelos() -> Dict[str, Any]:
    """Define os cinco classificadores supervisionados avaliados no estudo."""
    return {
        "Regressão Logística": LogisticRegression(max_iter=1000, C=0.5, random_state=SEED),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=6, min_samples_leaf=3, random_state=SEED
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=120, learning_rate=0.05, max_depth=3, random_state=SEED
        ),
        "SVM (RBF)": SVC(C=1.0, kernel="rbf", probability=True, random_state=SEED),
        "Rede Neural (MLP)": MLPClassifier(
            hidden_layer_sizes=(32, 16),
            max_iter=800,
            alpha=0.01,
            early_stopping=True,
            random_state=SEED,
        ),
    }


def _configurar_estilo_graficos() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["font.size"] = 10


def _gerar_grafico_comparativo(df_metricas: pd.DataFrame) -> None:
    colunas_plot = ["Acurácia", "Sensibilidade (Recall)", "F1-Score", "ROC-AUC"]
    df_melted = df_metricas.melt(
        id_vars="Modelo", value_vars=colunas_plot, var_name="Métrica", value_name="Valor"
    )

    plt.figure(figsize=(10, 5.5))
    ax = sns.barplot(
        data=df_melted,
        x="Modelo",
        y="Valor",
        hue="Métrica",
        palette="viridis",
    )
    ax.set_ylim(0.5, 1.05)
    ax.set_title("Comparativo de Desempenho dos Modelos (Conjunto de Teste)", fontweight="bold")
    ax.set_ylabel("Pontuação (0 a 1)")
    ax.set_xlabel("")
    plt.xticks(rotation=12, ha="right")
    plt.legend(title="Métrica", loc="lower right")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)

    plt.tight_layout()
    plt.savefig(PASTA_GRAFICOS / "comparativo_modelos.png")
    plt.close()


def _gerar_curvas_roc(curvas_roc: Dict[str, Tuple[np.ndarray, np.ndarray, float]]) -> None:
    plt.figure(figsize=(7.5, 6))
    cores = sns.color_palette("Set2", len(curvas_roc))

    for (nome, (fpr, tpr, auc_val)), cor in zip(curvas_roc.items(), cores):
        plt.plot(fpr, tpr, lw=2.2, color=cor, label=f"{nome} (AUC = {auc_val:.3f})")

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.2, label="Aleatório (AUC = 0.500)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.02])
    plt.xlabel("Taxa de Falsos Positivos (1 - Especificidade)")
    plt.ylabel("Taxa de Verdadeiros Positivos (Sensibilidade)")
    plt.title("Curvas ROC dos Classificadores Avaliados", fontweight="bold")
    plt.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(PASTA_GRAFICOS / "curvas_roc.png")
    plt.close()


def _gerar_matriz_confusao(y_true: pd.Series, y_pred: np.ndarray, nome_modelo: str) -> None:
    matriz = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 4.8))
    sns.heatmap(
        matriz,
        annot=True,
        fmt="d",
        cmap="YlGnBu",
        cbar=False,
        annot_kws={"size": 14, "weight": "bold"},
        xticklabels=["Baixo Risco (0)", "Alto Risco (1)"],
        yticklabels=["Saudável (0)", "Doença Cardíaca (1)"],
    )
    plt.title(f"Matriz de Confusão — {nome_modelo}", fontweight="bold")
    plt.ylabel("Diagnóstico Real")
    plt.xlabel("Diagnóstico Previsto")
    plt.tight_layout()
    plt.savefig(PASTA_GRAFICOS / "matriz_confusao_melhor_modelo.png")
    plt.close()


def _gerar_importancia_atributos(
    pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, nome_modelo: str
) -> pd.DataFrame:
    resultado_perm = permutation_importance(
        pipeline,
        X_test,
        y_test,
        n_repeats=25,
        random_state=SEED,
        scoring="roc_auc",
    )

    df_imp = pd.DataFrame(
        {
            "atributo": X_test.columns,
            "rotulo": [ROTULOS_ATRIBUTOS.get(col, col) for col in X_test.columns],
            "importancia_media": resultado_perm.importances_mean,
            "desvio_padrao": resultado_perm.importances_std,
        }
    ).sort_values(by="importancia_media", ascending=False)

    plt.figure(figsize=(9, 5.5))
    sns.barplot(
        data=df_imp,
        x="importancia_media",
        y="rotulo",
        hue="rotulo",
        palette="rocket",
        legend=False,
    )
    plt.axvline(0, color="gray", linestyle="--", linewidth=0.9)
    plt.title(f"Importância dos Atributos Clínicos (Permutação ROC-AUC) — {nome_modelo}", fontweight="bold")
    plt.xlabel("Redução Média na ROC-AUC ao Permutar o Atributo")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(PASTA_GRAFICOS / "importancia_atributos.png")
    plt.close()

    return df_imp


def treinar_e_avaliar() -> Dict[str, Any]:
    """Executa o experimento completo: validação cruzada, teste, gráficos e persistência."""
    PASTA_MODELOS.mkdir(parents=True, exist_ok=True)
    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    PASTA_GRAFICOS.mkdir(parents=True, exist_ok=True)

    _configurar_estilo_graficos()

    X, y = carregar_dados()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    modelos = definir_modelos()

    registros_metricas = []
    curvas_roc: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    pipelines_treinados: Dict[str, Pipeline] = {}
    previsoes_teste: Dict[str, np.ndarray] = {}

    print("=" * 72)
    print("CardioRisk AI — Treinamento e Avaliação Comparativa de Modelos")
    print(f"Total de amostras válidas: {len(X)} | Treino: {len(X_train)} | Teste: {len(X_test)}")
    print("=" * 72)

    for nome, estimador in modelos.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessamento", criar_preprocessador()),
                ("classificador", estimador),
            ]
        )

        # Validação cruzada estratificada (5 folds) no conjunto de treino
        scores_cv = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=["accuracy", "recall", "f1", "roc_auc"],
        )

        # Treino final e avaliação no conjunto de teste
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        curvas_roc[nome] = (fpr, tpr, auc)
        pipelines_treinados[nome] = pipeline
        previsoes_teste[nome] = y_pred

        registro = {
            "Modelo": nome,
            "CV Acurácia (5-fold)": round(float(scores_cv["test_accuracy"].mean()), 4),
            "CV ROC-AUC (5-fold)": round(float(scores_cv["test_roc_auc"].mean()), 4),
            "Acurácia": round(float(acc), 4),
            "Precisão": round(float(prec), 4),
            "Sensibilidade (Recall)": round(float(rec), 4),
            "F1-Score": round(float(f1), 4),
            "ROC-AUC": round(float(auc), 4),
        }
        registros_metricas.append(registro)

        print(
            f"{nome:<22} | Acurácia: {acc*100:5.2f}% | Recall: {rec*100:5.2f}% | "
            f"F1: {f1*100:5.2f}% | ROC-AUC: {auc:.4f} (CV: {scores_cv['test_roc_auc'].mean():.4f})"
        )

    df_metricas = pd.DataFrame(registros_metricas).sort_values(
        by=["ROC-AUC", "F1-Score", "Sensibilidade (Recall)"], ascending=False
    ).reset_index(drop=True)

    melhor_nome = df_metricas.loc[0, "Modelo"]
    melhor_pipeline = pipelines_treinados[melhor_nome]
    melhor_pred = previsoes_teste[melhor_nome]

    print("-" * 72)
    print(f"Modelo selecionado: {melhor_nome}")
    print("-" * 72)

    # Salvar artefatos e gráficos
    joblib.dump(
        {
            "nome_modelo": melhor_nome,
            "pipeline": melhor_pipeline,
            "colunas": list(X.columns),
        },
        CAMINHO_MELHOR_MODELO,
    )

    df_metricas.to_csv(CAMINHO_METRICAS_CSV, index=False, encoding="utf-8")
    _gerar_grafico_comparativo(df_metricas)
    _gerar_curvas_roc(curvas_roc)
    _gerar_matriz_confusao(y_test, melhor_pred, melhor_nome)
    df_imp = _gerar_importancia_atributos(melhor_pipeline, X_test, y_test, melhor_nome)

    resumo = {
        "total_amostras": int(len(X)),
        "amostras_treino": int(len(X_train)),
        "amostras_teste": int(len(X_test)),
        "distribuicao_classes": {
            "sem_doenca": int((y == 0).sum()),
            "com_doenca": int((y == 1).sum()),
        },
        "melhor_modelo": melhor_nome,
        "metricas": df_metricas.to_dict(orient="records"),
        "importancia_atributos": df_imp.head(8).to_dict(orient="records"),
    }

    with open(CAMINHO_METRICAS_JSON, "w", encoding="utf-8") as f:
        json.dump(resumo, f, ensure_ascii=False, indent=2)

    print(f"Modelo salvo em: {CAMINHO_MELHOR_MODELO}")
    print(f"Métricas salvas em: {CAMINHO_METRICAS_CSV}")
    print(f"Gráficos salvos em: {PASTA_GRAFICOS}")
    return resumo


if __name__ == "__main__":
    treinar_e_avaliar()
