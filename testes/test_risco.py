import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from risco.modelo import (
    ALVO, FEATURES, avaliar_cliente, carregar_dados, classificar, montar_features, treinar,
)

APP = str(Path(__file__).resolve().parent.parent / "app.py")
BOM = (200000, 20000, 15000, 0, 0, 0)
RUIM = (20000, 19000, 500, 3, 3, 5)


class TesteModelo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dados = carregar_dados()
        cls.modelo = treinar(cls.dados)

    def test_dados(self):
        self.assertEqual(len(self.dados), 29965)
        self.assertEqual(set(self.dados[ALVO]), {0, 1})
        X = montar_features(self.dados)
        self.assertEqual(list(X), FEATURES)
        self.assertFalse(X.isna().any().any())

    def test_primeiro_cliente(self):
        # Status 2, 2, -1, -1, -2, -2; limite 20000; fatura 3913; pagou 0, 689, 0
        linha = montar_features(self.dados).iloc[0].round(4).tolist()
        self.assertEqual(linha, [20000, 2, 2, 2, 0.1956, 229.6667])

    def test_faixas(self):
        self.assertEqual([classificar(p) for p in (0.19, 0.20, 0.49, 0.50)],
                         ["Baixo", "Médio", "Médio", "Alto"])

    def test_clientes_extremos(self):
        self.assertEqual(avaliar_cliente(self.modelo, *BOM)[1], "Baixo")
        self.assertEqual(avaliar_cliente(self.modelo, *RUIM)[1], "Alto")

    def test_mais_atraso_nunca_reduz_risco(self):
        p = [avaliar_cliente(self.modelo, 100000, 50000, 3000, n, n, min(n, 6))[0] for n in range(9)]
        self.assertEqual(p, sorted(p))

    def test_entradas_invalidas(self):
        for args in ((0, 1, 1, 0, 0, 0), (1000, -1, 1, 0, 0, 0),
                     (1000, 1, 1, 3, 2, 2), (1000, 1, 1, 0, 2, 0), (1000, 1, 1, 0, 0, 2)):
            with self.assertRaises(ValueError):
                avaliar_cliente(self.modelo, *args)


class TesteApp(unittest.TestCase):
    def enviar(self, valores=()):
        at = AppTest.from_file(APP, default_timeout=60).run()
        for campo, valor in zip(at.number_input, valores):
            campo.set_value(valor)
        at.button[0].click().run()
        self.assertFalse(at.exception)
        return at

    def test_vazio(self):
        at = self.enviar()
        self.assertEqual(len(at.warning), 1)
        self.assertFalse(at.metric)

    def test_baixo(self):
        self.assertIn("Baixo", self.enviar(BOM).success[0].value)

    def test_alto(self):
        self.assertIn("Alto", self.enviar(RUIM).error[0].value)

    def test_incoerente(self):
        at = self.enviar((100000, 1000, 1000, 3, 1, 1))
        self.assertIn("maior atraso", at.warning[0].value)
        self.assertFalse(at.metric)


if __name__ == "__main__":
    unittest.main()
