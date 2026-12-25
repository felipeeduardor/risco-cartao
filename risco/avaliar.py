"""Validação cruzada em 80% dos clientes e teste final nos outros 20%."""
import json

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from risco.modelo import (
    ALVO, METRICAS, RISCO_ALTO, RISCO_MEDIO,
    carregar_dados, criar_modelo, montar_features, treinar,
)


def main():
    treino, teste = train_test_split(
        dados := carregar_dados(), test_size=0.2, stratify=dados[ALVO], random_state=7
    )
    cv = StratifiedKFold(5, shuffle=True, random_state=1)
    auc_cv = cross_val_score(
        criar_modelo(), montar_features(treino), treino[ALVO], cv=cv, scoring="roc_auc"
    ).mean()

    y = teste[ALVO].to_numpy()
    p = treinar(treino).predict_proba(montar_features(teste))[:, 1]
    faixas = {
        "Baixo": p < RISCO_MEDIO,
        "Médio": (p >= RISCO_MEDIO) & (p < RISCO_ALTO),
        "Alto": p >= RISCO_ALTO,
    }
    metricas = {
        "clientes": len(dados),
        "clientes_teste": len(teste),
        "taxa_calote": round(float(y.mean()), 3),
        "auc_validacao": round(float(auc_cv), 3),
        "auc_teste": round(float(roc_auc_score(y, p)), 3),
        "faixas": {
            nome: {
                "clientes": round(float(f.mean()), 3),
                "calote_real": round(float(y[f].mean()), 3),
                "parte_dos_calotes": round(float(y[f].sum() / y.sum()), 3),
            }
            for nome, f in faixas.items()
        },
    }
    texto = json.dumps(metricas, indent=2, ensure_ascii=False)
    METRICAS.write_text(texto, encoding="utf-8")
    print(texto)


if __name__ == "__main__":
    main()
