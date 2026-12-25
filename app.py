import json

import streamlit as st

from risco.modelo import METRICAS, avaliar_cliente, carregar_dados, treinar

st.set_page_config(page_title="Risco de Calote no Cartão")


@st.cache_resource
def obter_modelo():
    dados = carregar_dados()
    return treinar(dados), int(dados["X1"].min()), int(dados["X1"].max())


modelo, limite_min, limite_max = obter_modelo()

st.title("Risco de Calote no Cartão de Crédito")
st.caption(
    "Projeto de estudo com dados de Taiwan de 2005, em dólares taiwaneses (NT$). "
    "Não use para decisões reais de crédito."
)

with st.form("cliente"):
    limite = st.number_input("Limite do cartão (NT$)", min_value=0, value=None, step=10000)
    fatura = st.number_input("Valor da fatura atual (NT$)", min_value=0, value=None, step=1000)
    pagamento = st.number_input(
        "Média paga por mês nos últimos 3 meses (NT$)", min_value=0, value=None, step=500
    )
    atual = st.number_input("Meses de atraso hoje", min_value=0, max_value=8, value=0)
    maior = st.number_input("Maior atraso nos últimos 6 meses (em meses)", min_value=0, max_value=8, value=0)
    meses = st.number_input("Em quantos dos últimos 6 meses houve atraso", min_value=0, max_value=6, value=0)
    enviado = st.form_submit_button("Avaliar risco")

if enviado:
    if not limite or None in (fatura, pagamento, atual, maior, meses):
        st.warning("Preencha todos os campos. O limite deve ser maior que zero.")
    else:
        try:
            probabilidade, risco = avaliar_cliente(
                modelo, limite, fatura, pagamento, atual, maior, meses
            )
        except ValueError as erro:
            st.warning(str(erro))
        else:
            if not limite_min <= limite <= limite_max:
                st.warning(
                    f"Limite fora da faixa dos dados ({limite_min} a {limite_max}). "
                    "O resultado é pouco confiável."
                )
            {"Baixo": st.success, "Médio": st.info, "Alto": st.error}[risco](f"Risco {risco}")
            st.metric("Probabilidade de calote no próximo mês", f"{probabilidade:.0%}")

if METRICAS.exists():
    m = json.loads(METRICAS.read_text(encoding="utf-8"))
    with st.expander("Qualidade do modelo"):
        st.write(
            f"Testado em {m['clientes_teste']} clientes que o modelo não viu. "
            f"AUC: {m['auc_teste']:.2f} (0,5 = acaso; 1,0 = perfeito)."
        )
        for nome, f in m["faixas"].items():
            st.write(
                f"- Risco {nome}: {f['clientes']:.0%} dos clientes; "
                f"{f['calote_real']:.0%} deles deram calote"
            )
