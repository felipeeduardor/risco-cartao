# Risco de Calote no Cartão de Crédito

App em Streamlit que estima a chance de um cliente não pagar o cartão no mês seguinte. Projeto de estudo: **não use para decisões reais de crédito**.

## Como rodar

```
pip install -r requirements.txt
streamlit run app.py
```

- `python -m unittest`: roda os testes
- `python -m risco.avaliar`: refaz a avaliação e atualiza `resultados/metricas.json`

## Organização

```
risco-cartao/
├── app.py               tela do Streamlit
├── risco/
│   ├── modelo.py        dados, treino e faixas de risco
│   └── avaliar.py       mede a qualidade do modelo
├── dados/               base de clientes (CSV)
├── resultados/          métricas mostradas no app
├── testes/              testes automáticos
└── requirements.txt     bibliotecas e versões
```

## Dados

[Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (UCI, I-Cheng Yeh): 30.000 clientes de Taiwan em 2005, com valores em NT$. Foram removidas 35 linhas repetidas; 22% dos clientes deram calote.

## Modelo

HistGradientBoosting com seis variáveis: limite, atraso atual, maior atraso, meses com atraso, uso do limite e pagamento médio. Mais atraso nunca reduz o risco calculado.

Sexo, estado civil, idade e educação não são usados. Incluí-los com todas as colunas não trouxe ganho relevante.

| Modelo (validação cruzada) | AUC |
|---|---|
| **HistGradientBoosting, 6 variáveis** | 0,777 |
| HistGradientBoosting, todas as colunas | 0,778 |
| Random Forest, 6 variáveis | 0,773 |
| Regressão Logística, 6 variáveis | 0,754 |

A versão final, com as restrições de atraso, limite e pagamento, teve AUC de 0,779 na validação.

## Resultado no teste final

5.993 clientes separados antes das escolhas de modelo. AUC: **0,794**.

| Risco | Probabilidade | Clientes | Deram calote |
|---|---|---|---|
| Baixo | menos de 20% | 66% | 11% |
| Médio | 20% a 50% | 22% | 31% |
| Alto | 50% ou mais | 12% | 71% |

## Limitações

- 31% dos calotes vêm de clientes classificados como risco baixo.
- Os dados são antigos e de outro país: o modelo não vale para o Brasil sem novos dados.
- Serve para quem já tem cartão, não para aprovar um cliente novo.
