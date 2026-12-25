"""Dados, treino e faixas de risco. Não depende do Streamlit."""
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

PASTA = Path(__file__).resolve().parent.parent
CSV = PASTA / "dados" / "clientes_cartao.csv"
METRICAS = PASTA / "resultados" / "metricas.json"

ALVO = "Y"  # 1 = não pagou no mês seguinte
# Na base, X6..X11 / X12..X17 / X18..X23 vão do mês mais recente ao mais antigo.
STATUS = [f"X{i}" for i in range(6, 12)]
FATURA_ATUAL = "X12"
PAGAMENTOS_3_MESES = ["X18", "X19", "X20"]

FEATURES = [
    "limite", "atraso_atual", "maior_atraso", "meses_com_atraso",
    "uso_do_limite", "pagamento_medio",
]

# Probabilidade de calote no mês seguinte.
RISCO_MEDIO = 0.20
RISCO_ALTO = 0.50


def carregar_dados(caminho=CSV):
    return pd.read_csv(caminho).drop(columns="ID").drop_duplicates(ignore_index=True)


def montar_features(dados):
    # Valores <= 0 em STATUS significam pagamento em dia (ou cartão sem uso).
    atrasos = dados[STATUS].clip(lower=0)
    return pd.DataFrame(
        {
            "limite": dados["X1"],
            "atraso_atual": atrasos[STATUS[0]],
            "maior_atraso": atrasos.max(axis=1),
            "meses_com_atraso": (atrasos > 0).sum(axis=1),
            "uso_do_limite": dados[FATURA_ATUAL] / dados["X1"],
            "pagamento_medio": dados[PAGAMENTOS_3_MESES].mean(axis=1),
        }
    )[FEATURES].astype(float)


def criar_modelo():
    return HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.05, max_leaf_nodes=12, min_samples_leaf=60,
        l2_regularization=5, random_state=7,
        # Mais atraso nunca reduz o risco; limite e pagamento maiores nunca aumentam.
        monotonic_cst={
            "limite": -1, "atraso_atual": 1, "maior_atraso": 1,
            "meses_com_atraso": 1, "pagamento_medio": -1,
        },
    )


def treinar(dados):
    return criar_modelo().fit(montar_features(dados), dados[ALVO])


def classificar(probabilidade):
    if probabilidade >= RISCO_ALTO:
        return "Alto"
    if probabilidade >= RISCO_MEDIO:
        return "Médio"
    return "Baixo"


def avaliar_cliente(modelo, limite, fatura, pagamento_medio,
                    atraso_atual, maior_atraso, meses_com_atraso):
    if limite <= 0 or fatura < 0 or pagamento_medio < 0:
        raise ValueError("O limite deve ser maior que zero e os valores não podem ser negativos.")
    if maior_atraso < atraso_atual:
        raise ValueError("O maior atraso não pode ser menor que o atraso atual.")
    if (maior_atraso > 0) != (meses_com_atraso > 0):
        raise ValueError("O maior atraso e os meses com atraso devem ser ambos zero ou ambos maiores que zero.")
    cliente = pd.DataFrame(
        [[limite, atraso_atual, maior_atraso, meses_com_atraso, fatura / limite, pagamento_medio]],
        columns=FEATURES, dtype=float,
    )
    probabilidade = float(modelo.predict_proba(cliente)[0, 1])
    return probabilidade, classificar(probabilidade)
