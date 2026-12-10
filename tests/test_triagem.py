from datetime import datetime
import unittest

from triagem import definir_prioridade, exportar_csv_relatorio, registro_para_relatorio


class IntegrationContractTests(unittest.TestCase):
    def test_exports_ticket_in_report_contract(self):
        result = {
            "categoria": "Active Directory",
            "prioridade": "Alta",
            "confianca": 0.41,
            "sla_horas": 4,
        }
        record = registro_para_relatorio(
            "I cannot log on; the account seems locked.",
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
        self.assertIn("CH-TESTE;2026-12-06 16:45:00;;Active Directory;Alta;Aberto;4;0.41;triagem-ia;", csv_text)
        self.assertIn('"I cannot log on; the account seems locked."', csv_text)


class PriorityRuleTests(unittest.TestCase):
    def test_priority_is_rule_only(self):
        self.assertEqual(definir_prioridade("Ninguém consegue trabalhar, urgente"), "Alta")
        self.assertEqual(definir_prioridade("Please install the software when possible"), "Baixa")
        self.assertEqual(definir_prioridade("Outlook is not synchronizing"), "Média")


if __name__ == "__main__":
    unittest.main()
