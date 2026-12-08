"""Módulo de carregamento, limpeza e pré-processamento do dataset UCI Cleveland."""

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

COLUNAS_DATASET = [
    "idade",
    "sexo",
    "tipo_dor_peito",
    "pressao_arterial",
    "colesterol",
    "glicemia_jejum",
    "eletrocardiograma",
    "freq_cardiaca_max",
    "angina_exercicio",
    "depressao_st",
    "inclinacao_st",
    "num_vasos",
    "talio",
    "diagnostico",
]

ATRIBUTOS_NUMERICOS = [
    "idade",
    "pressao_arterial",
    "colesterol",
    "freq_cardiaca_max",
    "depressao_st",
    "num_vasos",
]

ATRIBUTOS_BINARIOS = [
    "sexo",
    "glicemia_jejum",
    "angina_exercicio",
]

ATRIBUTOS_CATEGORICOS = [
    "tipo_dor_peito",
    "eletrocardiograma",
    "inclinacao_st",
    "talio",
]

ROTULOS_ATRIBUTOS = {
    "idade": "Idade (anos)",
    "sexo": "Sexo Biológico",
    "tipo_dor_peito": "Tipo de Dor no Peito",
    "pressao_arterial": "Pressão Arterial em Repouso (mmHg)",
    "colesterol": "Colesterol Sérico (mg/dl)",
    "glicemia_jejum": "Glicemia em Jejum > 120 mg/dl",
    "eletrocardiograma": "ECG em Repouso",
    "freq_cardiaca_max": "Frequência Cardíaca Máxima (bpm)",
    "angina_exercicio": "Angina Induzida por Exercício",
    "depressao_st": "Depressão do Segmento ST",
    "inclinacao_st": "Inclinação do Segmento ST",
    "num_vasos": "Nº de Vasos Principais Coloridos",
    "talio": "Teste de Tálio (Cintilografia)",
}

CAMINHO_DATASET_PADRAO = Path(__file__).resolve().parent.parent / "dados" / "processed.cleveland.data"


def carregar_dados(caminho: Path = CAMINHO_DATASET_PADRAO) -> Tuple[pd.DataFrame, pd.Series]:
    """Carrega e limpa o conjunto de dados Cleveland Heart Disease (UCI).

    Converte o alvo multiclasse (0 a 4) em classificação binária:
    - 0: Ausência de doença cardíaca
    - 1: Presença de doença cardíaca (graus 1 a 4)
    """
    df = pd.read_csv(caminho, names=COLUNAS_DATASET, na_values="?")
    df = df.dropna().reset_index(drop=True)

    # Binarização do diagnóstico clínico
    df["diagnostico"] = (df["diagnostico"] > 0).astype(int)

    X = df.drop(columns=["diagnostico"])
    y = df["diagnostico"]
    return X, y


def criar_preprocessador() -> ColumnTransformer:
    """Cria o transformador de pré-processamento para os modelos de ML.

    - Atributos numéricos: imputação por mediana + padronização (StandardScaler).
    - Atributos binários: imputação por moda (mantidos em 0/1).
    - Atributos categóricos nominais: imputação por moda + One-Hot Encoding.
    """
    pipeline_numerico = Pipeline(
        steps=[
            ("imputador", SimpleImputer(strategy="median")),
            ("escalonador", StandardScaler()),
        ]
    )

    pipeline_binario = Pipeline(
        steps=[
            ("imputador", SimpleImputer(strategy="most_frequent")),
        ]
    )

    pipeline_categorico = Pipeline(
        steps=[
            ("imputador", SimpleImputer(strategy="most_frequent")),
            ("codificador", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numerico", pipeline_numerico, ATRIBUTOS_NUMERICOS),
            ("binario", pipeline_binario, ATRIBUTOS_BINARIOS),
            ("categorico", pipeline_categorico, ATRIBUTOS_CATEGORICOS),
        ]
    )
