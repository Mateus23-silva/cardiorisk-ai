"""Interface web interativa do CardioRisk AI utilizando Gradio Blocks."""

import json
from typing import Tuple

import gradio as gr
import joblib
import pandas as pd

from src.treinamento import (
    CAMINHO_MELHOR_MODELO,
    CAMINHO_METRICAS_CSV,
    CAMINHO_METRICAS_JSON,
    PASTA_GRAFICOS,
    treinar_e_avaliar,
)

OPCOES_SEXO = [
    ("Feminino", 0),
    ("Masculino", 1),
]

OPCOES_DOR_PEITO = [
    ("1 — Angina Típica", 1),
    ("2 — Angina Atípica", 2),
    ("3 — Dor Não Anginosa", 3),
    ("4 — Assintomático", 4),
]

OPCOES_SIM_NAO = [
    ("Não", 0),
    ("Sim", 1),
]

OPCOES_ECG = [
    ("0 — Normal", 0),
    ("1 — Anormalidade de onda ST-T", 1),
    ("2 — Provável hipertrofia ventricular esquerda", 2),
]

OPCOES_INCLINACAO_ST = [
    ("1 — Ascendente (Upsloping)", 1),
    ("2 — Plana (Flat)", 2),
    ("3 — Descendente (Downsloping)", 3),
]

OPCOES_TALIO = [
    ("3 — Fluxo Normal", 3),
    ("6 — Defeito Fixo", 6),
    ("7 — Defeito Reversível", 7),
]


def _garantir_artefatos() -> Tuple[dict, dict, pd.DataFrame]:
    if not CAMINHO_MELHOR_MODELO.exists() or not CAMINHO_METRICAS_JSON.exists():
        treinar_e_avaliar()

    artefato_modelo = joblib.load(CAMINHO_MELHOR_MODELO)
    with open(CAMINHO_METRICAS_JSON, "r", encoding="utf-8") as f:
        resumo = json.load(f)
    df_metricas = pd.read_csv(CAMINHO_METRICAS_CSV)
    return artefato_modelo, resumo, df_metricas


def _analisar_fatores_clinicos(dados: dict) -> str:
    """Destaca indicadores clínicos relevantes preenchidos para apoiar a interpretação."""
    alertas = []
    if dados["pressao_arterial"] >= 140:
        alertas.append(f"- **Pressão arterial elevada** ({dados['pressao_arterial']:.0f} mmHg >= 140 mmHg).")
    if dados["colesterol"] >= 240:
        alertas.append(f"- **Colesterol sérico alto** ({dados['colesterol']:.0f} mg/dl >= 240 mg/dl).")
    if dados["glicemia_jejum"] == 1:
        alertas.append("- **Glicemia em jejum acima de 120 mg/dl** (indício de alteração glicêmica).")
    if dados["angina_exercicio"] == 1:
        alertas.append("- **Angina induzida por esforço físico** relatada.")
    if dados["depressao_st"] >= 1.5:
        alertas.append(f"- **Depressão relevante do segmento ST** ({dados['depressao_st']:.1f}).")
    if dados["num_vasos"] >= 1:
        alertas.append(f"- **{int(dados['num_vasos'])} vaso(s) principal(is) comprometido(s)** na fluoroscopia.")
    if dados["talio"] in (6, 7):
        tipo_defeito = "defeito fixo" if dados["talio"] == 6 else "defeito reversível"
        alertas.append(f"- **Teste de Tálio alterado** ({tipo_defeito} de perfusão).")
    if dados["tipo_dor_peito"] == 4:
        alertas.append("- **Quadro assintomático de dor torácica** (frequentemente associado a isquemia silenciosa no dataset Cleveland).")

    if not alertas:
        return "Nenhum fator de alerta crítico isolado foi identificado nos parâmetros informados."
    return "\n".join(alertas)


def construir_interface() -> gr.Blocks:
    artefato_modelo, resumo, df_metricas = _garantir_artefatos()
    pipeline = artefato_modelo["pipeline"]
    nome_modelo = artefato_modelo["nome_modelo"]

    def avaliar_paciente(
        idade,
        sexo,
        tipo_dor_peito,
        pressao_arterial,
        colesterol,
        glicemia_jejum,
        eletrocardiograma,
        freq_cardiaca_max,
        angina_exercicio,
        depressao_st,
        inclinacao_st,
        num_vasos,
        talio,
    ):
        dados = {
            "idade": float(idade),
            "sexo": float(sexo),
            "tipo_dor_peito": float(tipo_dor_peito),
            "pressao_arterial": float(pressao_arterial),
            "colesterol": float(colesterol),
            "glicemia_jejum": float(glicemia_jejum),
            "eletrocardiograma": float(eletrocardiograma),
            "freq_cardiaca_max": float(freq_cardiaca_max),
            "angina_exercicio": float(angina_exercicio),
            "depressao_st": float(depressao_st),
            "inclinacao_st": float(inclinacao_st),
            "num_vasos": float(num_vasos),
            "talio": float(talio),
        }

        df_entrada = pd.DataFrame([dados])
        prob_doenca = float(pipeline.predict_proba(df_entrada)[0][1])
        prob_saudavel = 1.0 - prob_doenca

        if prob_doenca >= 0.65:
            faixa = "ALTO RISCO"
            recomendacao = (
                "Probabilidade elevada de doença cardíaca. Recomenda-se encaminhamento "
                "prioritário para avaliação cardiológica especializada."
            )
            badge = "🔴"
        elif prob_doenca >= 0.35:
            faixa = "RISCO MODERADO"
            recomendacao = (
                "Risco intermediário identificado. Recomenda-se investigação clínica "
                "complementar e acompanhamento dos fatores de risco."
            )
            badge = "🟡"
        else:
            faixa = "BAIXO RISCO"
            recomendacao = (
                "Baixa probabilidade estimada no momento. Manter acompanhamento preventivo "
                "e hábitos cardiovasculares saudáveis."
            )
            badge = "🟢"

        fatores_md = _analisar_fatores_clinicos(dados)

        relatorio = (
            f"### {badge} Classificação: **{faixa}**\n\n"
            f"- **Probabilidade estimada de doença cardíaca:** `{prob_doenca * 100:.1f}%`\n"
            f"- **Modelo em produção:** `{nome_modelo}`\n\n"
            f"**Orientação Preliminar:** {recomendacao}\n\n"
            f"#### Principais Fatores Observados\n{fatores_md}\n\n"
            f"> *Aviso acadêmico: este sistema é uma ferramenta de apoio educacional/triagem "
            f"baseada em Aprendizado de Máquina e não substitui o diagnóstico médico.*"
        )

        distribuicao = {
            "Risco de Doença Cardíaca": prob_doenca,
            "Perfil Sem Doença Cardíaca": prob_saudavel,
        }
        return distribuicao, relatorio

    def carregar_perfil_baixo():
        return (38, 0, 2, 118, 185, 0, 0, 178, 0, 0.0, 1, 0, 3)

    def carregar_perfil_moderado():
        return (56, 1, 3, 138, 248, 0, 2, 146, 0, 1.2, 2, 1, 3)

    def carregar_perfil_alto():
        return (64, 1, 4, 160, 286, 1, 2, 108, 1, 2.6, 2, 2, 7)

    with gr.Blocks(title="CardioRisk AI — Avaliação de Risco Cardiovascular") as demo:
        gr.Markdown(
            """
            # 🫀 CardioRisk AI — Sistema Inteligente de Avaliação de Risco Cardiovascular
            **Disciplina de Inteligência Artificial — IFPB Campus Esperança**  
            **Equipe:** Mateus Miranda & Arthur Henrique  
            Sistema de apoio à triagem clínica baseado em comparação de múltiplos modelos de Aprendizado de Máquina Supervisionado (dataset *UCI Cleveland Heart Disease*).
            """
        )

        with gr.Tabs():
            with gr.Tab("🩺 Avaliação Clínica"):
                gr.Markdown("Preencha os parâmetros clínicos abaixo ou carregue um perfil de exemplo para testar:")

                with gr.Row():
                    btn_baixo = gr.Button("🟢 Exemplo: Baixo Risco", variant="secondary")
                    btn_mod = gr.Button("🟡 Exemplo: Risco Moderado", variant="secondary")
                    btn_alto = gr.Button("🔴 Exemplo: Alto Risco", variant="secondary")

                with gr.Row():
                    with gr.Column(scale=1):
                        idade = gr.Slider(20, 90, value=54, step=1, label="Idade (anos)")
                        sexo = gr.Radio(choices=OPCOES_SEXO, value=1, label="Sexo Biológico")
                        tipo_dor_peito = gr.Dropdown(
                            choices=OPCOES_DOR_PEITO, value=3, label="Tipo de Dor no Peito"
                        )
                        pressao_arterial = gr.Slider(
                            80, 220, value=130, step=1, label="Pressão Arterial em Repouso (mmHg)"
                        )
                        colesterol = gr.Slider(
                            100, 560, value=230, step=1, label="Colesterol Sérico (mg/dl)"
                        )
                        glicemia_jejum = gr.Radio(
                            choices=OPCOES_SIM_NAO, value=0, label="Glicemia em Jejum > 120 mg/dl?"
                        )
                        eletrocardiograma = gr.Dropdown(
                            choices=OPCOES_ECG, value=0, label="Eletrocardiograma em Repouso"
                        )

                    with gr.Column(scale=1):
                        freq_cardiaca_max = gr.Slider(
                            60, 210, value=150, step=1, label="Frequência Cardíaca Máxima (bpm)"
                        )
                        angina_exercicio = gr.Radio(
                            choices=OPCOES_SIM_NAO, value=0, label="Angina Induzida por Exercício?"
                        )
                        depressao_st = gr.Slider(
                            0.0, 6.5, value=1.0, step=0.1, label="Depressão do Segmento ST (Oldpeak)"
                        )
                        inclinacao_st = gr.Dropdown(
                            choices=OPCOES_INCLINACAO_ST, value=1, label="Inclinação do Segmento ST"
                        )
                        num_vasos = gr.Slider(
                            0, 3, value=0, step=1, label="Nº de Vasos Principais Coloridos (Fluoroscopia)"
                        )
                        talio = gr.Dropdown(
                            choices=OPCOES_TALIO, value=3, label="Resultado do Teste de Tálio"
                        )

                btn_avaliar = gr.Button("Realizar Avaliação de Risco", variant="primary")

                with gr.Row():
                    saida_prob = gr.Label(label="Probabilidades Estimadas", num_top_classes=2)
                    saida_relatorio = gr.Markdown(label="Laudo Preliminar da IA")

                entradas = [
                    idade,
                    sexo,
                    tipo_dor_peito,
                    pressao_arterial,
                    colesterol,
                    glicemia_jejum,
                    eletrocardiograma,
                    freq_cardiaca_max,
                    angina_exercicio,
                    depressao_st,
                    inclinacao_st,
                    num_vasos,
                    talio,
                ]

                btn_avaliar.click(
                    fn=avaliar_paciente,
                    inputs=entradas,
                    outputs=[saida_prob, saida_relatorio],
                )
                btn_baixo.click(fn=carregar_perfil_baixo, outputs=entradas)
                btn_mod.click(fn=carregar_perfil_moderado, outputs=entradas)
                btn_alto.click(fn=carregar_perfil_alto, outputs=entradas)

            with gr.Tab("📊 Desempenho dos Modelos & Gráficos"):
                gr.Markdown(
                    f"""
                    ### Resumo Experimental
                    - **Dataset:** UCI Cleveland Heart Disease (`{resumo['total_amostras']}` amostras válidas — `{resumo['distribuicao_classes']['sem_doenca']}` sem doença / `{resumo['distribuicao_classes']['com_doenca']}` com doença)
                    - **Divisão:** `{resumo['amostras_treino']}` treino (com Validação Cruzada Estratificada 5-fold) e `{resumo['amostras_teste']}` teste
                    - **Melhor Modelo Selecionado:** **{resumo['melhor_modelo']}**
                    """
                )
                gr.Dataframe(value=df_metricas, label="Tabela Comparativa de Métricas", interactive=False)

                with gr.Row():
                    gr.Image(
                        value=str(PASTA_GRAFICOS / "comparativo_modelos.png"),
                        label="Comparativo de Métricas",
                    )
                    gr.Image(
                        value=str(PASTA_GRAFICOS / "curvas_roc.png"),
                        label="Curvas ROC",
                    )

                with gr.Row():
                    gr.Image(
                        value=str(PASTA_GRAFICOS / "matriz_confusao_melhor_modelo.png"),
                        label="Matriz de Confusão do Melhor Modelo",
                    )
                    gr.Image(
                        value=str(PASTA_GRAFICOS / "importancia_atributos.png"),
                        label="Importância dos Atributos Clínicos",
                    )

    return demo


def iniciar_app() -> None:
    demo = construir_interface()
    demo.launch(inbrowser=True)
