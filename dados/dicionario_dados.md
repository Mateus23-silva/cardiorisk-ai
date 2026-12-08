# Dicionário de Dados — UCI Cleveland Heart Disease

Conjunto de dados clínico oriundo do *UCI Machine Learning Repository* (`processed.cleveland.data`), contendo **303 registros originais** (**297 amostras válidas** após remoção de registros com valores ausentes `?`).

## Descrição dos Atributos

| # | Coluna | Tipo | Domínio / Codificação Real (Cleveland) | Significado Clínico |
|---|--------|------|----------------------------------------|---------------------|
| 1 | `idade` | Numérico | 29 a 77 anos | Idade do paciente em anos. |
| 2 | `sexo` | Binário | `0` = Feminino; `1` = Masculino | Sexo biológico do paciente. |
| 3 | `tipo_dor_peito` | Categórico | `1` = Angina típica; `2` = Angina atípica; `3` = Dor não anginosa; `4` = Assintomático | Classificação clínica da dor torácica. |
| 4 | `pressao_arterial` | Numérico | 94 a 200 mmHg | Pressão arterial sistólica em repouso na admissão hospitalar (referência: < 120 mmHg normal; ≥ 140 mmHg hipertensão). |
| 5 | `colesterol` | Numérico | 126 a 564 mg/dl | Colesterol sérico total (referência: < 200 mg/dl desejável; ≥ 240 mg/dl elevado). |
| 6 | `glicemia_jejum` | Binário | `0` = ≤ 120 mg/dl; `1` = > 120 mg/dl | Indicador de hiperglicemia em jejum. |
| 7 | `eletrocardiograma` | Categórico | `0` = Normal; `1` = Anormalidade ST-T; `2` = Provável hipertrofia ventricular esquerda | Resultado do eletrocardiograma (ECG) em repouso. |
| 8 | `freq_cardiaca_max` | Numérico | 71 a 202 bpm | Frequência cardíaca máxima atingida durante teste ergométrico. |
| 9 | `angina_exercicio` | Binário | `0` = Não; `1` = Sim | Presença de dor anginosa induzida por esforço físico. |
| 10 | `depressao_st` | Numérico | 0.0 a 6.2 | Depressão do segmento ST induzida por exercício em relação ao repouso (*oldpeak*). |
| 11 | `inclinacao_st` | Categórico | `1` = Ascendente; `2` = Plana; `3` = Descendente | Inclinação do segmento ST no pico do exercício. |
| 12 | `num_vasos` | Numérico | `0` a `3` | Quantidade de vasos principais coloridos por fluoroscopia (indica comprometimento arterial). |
| 13 | `talio` | Categórico | `3` = Normal; `6` = Defeito fixo; `7` = Defeito reversível | Resultado da cintilografia miocárdica com Tálio. |
| 14 | `diagnostico` | Alvo | Original `0..4` → Binarizado: `0` (Sem doença) / `1` (Com doença) | Presença angiográfica de estenose (> 50% de estreitamento em pelo menos um vaso principal). |

## Perfis de Exemplo para Simulação

### 1. Perfil Baixo Risco
- Idade: `38` | Sexo: `0` (Feminino) | Dor no peito: `2` (Angina atípica)
- Pressão arterial: `118 mmHg` | Colesterol: `185 mg/dl` | Glicemia > 120: `0` (Não)
- ECG: `0` (Normal) | FC Máxima: `178 bpm` | Angina exercício: `0` (Não)
- Depressão ST: `0.0` | Inclinação ST: `1` (Ascendente) | Vasos: `0` | Tálio: `3` (Normal)

### 2. Perfil Alto Risco
- Idade: `64` | Sexo: `1` (Masculino) | Dor no peito: `4` (Assintomático)
- Pressão arterial: `160 mmHg` | Colesterol: `286 mg/dl` | Glicemia > 120: `1` (Sim)
- ECG: `2` (Hipertrofia) | FC Máxima: `108 bpm` | Angina exercício: `1` (Sim)
- Depressão ST: `2.6` | Inclinação ST: `2` (Plana) | Vasos: `2` | Tálio: `7` (Defeito reversível)
