from datetime import datetime
import unittest

from triagem import exportar_csv_relatorio, registro_para_relatorio


class IntegrationContractTests(unittest.TestCase):
    def test_exports_ticket_in_report_contract(self):
        result = {
            "categoria": "Rede",
            "prioridade": "Alta",
            "confianca": 0.87,
            "sla_horas": 4,
        }
        record = registro_para_relatorio(
            "A internet do setor caiu; ninguém consegue trabalhar.",
            result,
            abertura=datetime(2026, 12, 6, 16, 45),
            chamado_id="CH-TESTE",
        )
        csv_text = exportar_csv_relatorio([record])

        self.assertIn(
            "id;abertura;fechamento;categoria;prioridade;status;sla_horas;"
            "confianca_categoria;origem_triagem;descricao",
            csv_text,
        )
        self.assertIn("CH-TESTE;2026-12-06 16:45:00;;Rede;Alta;Aberto;4;0.87;triagem-ia;", csv_text)
        self.assertIn('"A internet do setor caiu; ninguém consegue trabalhar."', csv_text)


if __name__ == "__main__":
    unittest.main()
