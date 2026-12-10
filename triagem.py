"""
Triagem inteligente de chamados de suporte com IA.

Classifica um chamado em uma de 7 categorias reais de suporte de TI,
define a prioridade por regras explícitas de impacto, sugere uma
primeira resposta e indica a meta de SLA — tudo a partir do texto que
o usuário escreveu ao abrir o chamado.

Como funciona
------------
Categoria: classificador TF-IDF (palavras 1-2 gramas + caracteres
3-5 gramas) + Regressão Logística balanceada (scikit-learn), treinado
nos 1.572 chamados reais de treino do dataset público
"Classification of IT Support Tickets" (Zenodo, CC BY 4.0,
DOI 10.5281/zenodo.7648117) e avaliado nos 657 chamados de teste da
divisão oficial. Os textos são majoritariamente em inglês.

Prioridade: o dataset não tem rótulo de prioridade, então ela NÃO é
prevista por ML. É definida só por regras auditáveis de impacto
(ex.: "ninguém consegue trabalhar", "audiência hoje", "urgent",
"nobody can work"), com Média como padrão. Não há métrica de
prioridade — seria inventada.

Antes de usar, baixe e prepare os dados (só os 4 CSVs oficiais):
    python dados/preparar_dados.py

Uso (linha de comando)
-----------------------
    python triagem.py "I cannot log on, my password is not accepted"

    python triagem.py --avaliar   # métricas reais no conjunto de teste
    python triagem.py "texto do chamado" --csv  # CSV para o relatório
"""

import csv
from datetime import datetime
from io import StringIO
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

BASE_DIR = Path(__file__).resolve().parent
DADOS = BASE_DIR / "dados" / "chamados_reais.csv"
METRICAS = BASE_DIR / "dados" / "metricas.json"

# Rótulos originais do dataset e nome de exibição em português.
CATEGORIAS = {
    "Active Directory": "Active Directory",
    "Computer-Services": "Serviços de computador",
    "EOL": "Fim de vida útil (EOL)",
    "Fileservice": "Arquivos e pastas compartilhadas",
    "O365": "Microsoft 365 (O365)",
    "Software": "Software",
    "Support general": "Suporte geral",
}

# Sugestão de primeira resposta por categoria (nome de exibição).
SUGESTOES = {
    "Active Directory": (
        "Confirmar o usuário no Active Directory, verificar bloqueio, grupos "
        "de acesso e validade de senha/certificado."
    ),
    "Serviços de computador": (
        "Fazer diagnóstico do equipamento (cabos, fonte, memória e periféricos), "
        "testar com outro equipamento e avaliar necessidade de troca."
    ),
    "Fim de vida útil (EOL)": (
        "Confirmar o ciclo de vida do equipamento, planejar a substituição e "
        "agendar a migração dos dados do usuário."
    ),
    "Arquivos e pastas compartilhadas": (
        "Verificar permissões da pasta compartilhada, grupos de acesso e se o "
        "usuário alcança o servidor de arquivos pela rede."
    ),
    "Microsoft 365 (O365)": (
        "Verificar licença e status da conta no Microsoft 365, sincronização "
        "do Outlook/Teams e autenticação multifator."
    ),
    "Software": (
        "Reproduzir o erro, registrar a mensagem exata e verificar versão, "
        "atualizações recentes e logs do sistema."
    ),
    "Suporte geral": (
        "Confirmar o impacto e o escopo do problema com o solicitante e "
        "encaminhar para a fila especializada correspondente."
    ),
}

# Metas de SLA de exemplo (inspiradas em práticas ITIL).
SLA = {
    "Alta": "1ª resposta em 1h · resolução em 4h",
    "Média": "1ª resposta em 4h · resolução em 8h",
    "Baixa": "1ª resposta em 8h · resolução em 24h",
}

# Meta numérica de resolução usada no CSV compartilhado com o projeto
# "Relatório automático de chamados de suporte".
SLA_HORAS = {"Alta": 4, "Média": 8, "Baixa": 24}

# Contrato de integração entre a triagem e o relatório. Os dois projetos
# continuam independentes; este CSV é a ponte entre eles.
COLUNAS_RELATORIO = [
    "id",
    "abertura",
    "fechamento",
    "categoria",
    "prioridade",
    "status",
    "sla_horas",
    "confianca_categoria",
    "origem_triagem",
    "descricao",
]

# Sinais de impacto/urgência que definem a prioridade por regra.
# O dataset público não traz rótulo de prioridade; na triagem real, o
# impacto (quantas pessoas paradas, audiência hoje) é o que define a
# urgência — por isso regras explícitas e auditáveis, em PT e EN,
# em vez de uma previsão de ML sem base para medir.
SINAIS_ALTA = [
    "ninguém consegue", "todo o setor", "toda a sala", "prédio inteiro",
    "anexo inteiro", "audiência", "não consigo trabalhar", "urgente",
    "parado", "parada", "sem rede", "fora do ar", "bloquead", "tela azul",
    "erro 500", "não consigo acessar", "não consigo entrar", "venceu",
    "vencido", "desliga sozinho", "reinicia sozinho", "não liga",
    "apitando", "cheiro de queimado",
    "urgent", "nobody can work", "whole department", "entire office",
    "cannot work", "can't work", "locked out", "account locked", "locked",
    "down for everyone", "critical", "asap", "deadline today",
]
SINAIS_BAIXA = [
    "configurar", "instalar", "criar usuário", "criar login", "trocar",
    "cadastrar", "quando puder", "preciso de outro", "atualizar o office",
    "assinatura de e-mail",
    "please install", "please create", "when possible", "no rush",
    "new employee", "request access", "please grant",
]


def definir_prioridade(texto: str) -> str:
    """Prioridade só por regra de impacto: Alta, Baixa ou Média (padrão)."""
    t = texto.lower()
    if any(s in t for s in SINAIS_ALTA):
        return "Alta"
    if any(s in t for s in SINAIS_BAIXA):
        return "Baixa"
    return "Média"


# Compatibilidade com a API anterior (modelo + regra). A prioridade
# agora é só regra; o segundo argumento é ignorado.
def ajustar_prioridade(texto: str, prioridade_ml: str = "Média") -> str:
    return definir_prioridade(texto)


def carregar_dados(caminho=DADOS) -> pd.DataFrame:
    caminho = Path(caminho)
    if not caminho.exists():
        raise SystemExit(
            f"Base não encontrada em {caminho}. "
            "Rode antes: python dados/preparar_dados.py"
        )
    return pd.read_csv(caminho)


def pipeline():
    """TF-IDF de palavras (1-2 gramas) + caracteres (3-5 gramas) +
    Regressão Logística balanceada (as 7 classes são desbalanceadas:
    de 45 a 546 exemplos no treino)."""
    return Pipeline([
        ("features", FeatureUnion([
            ("palavras", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("caracteres", TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ])),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def treinar(df: pd.DataFrame):
    """Treina o classificador de categoria no conjunto de treino oficial."""
    treino = df[df["conjunto"] == "treino"] if "conjunto" in df else df
    modelo = pipeline()
    modelo.fit(treino["texto"], treino["categoria_original"])
    return modelo


def classificar(texto: str, modelo) -> dict:
    """Classifica um chamado: categoria (ML), prioridade (regra),
    confiança, sugestão de primeira resposta e meta de SLA."""
    categoria_original = str(modelo.predict([texto])[0])
    probas = modelo.predict_proba([texto])[0]
    confianca = float(probas.max())

    categoria = CATEGORIAS[categoria_original]
    prioridade = definir_prioridade(texto)

    return {
        "categoria": categoria,
        "categoria_original": categoria_original,
        "prioridade": prioridade,
        "confianca": round(confianca, 2),
        "sugestao": SUGESTOES[categoria],
        "sla": SLA[prioridade],
        "sla_horas": SLA_HORAS[prioridade],
    }


def registro_para_relatorio(
    texto: str,
    resultado: dict,
    abertura: datetime | None = None,
    chamado_id: str = "",
) -> dict:
    """Monta uma linha no formato aceito pelo relatório de chamados."""
    abertura = abertura or datetime.now().astimezone()
    return {
        "id": chamado_id,
        "abertura": abertura.strftime("%Y-%m-%d %H:%M:%S"),
        "fechamento": "",
        "categoria": resultado["categoria"],
        "prioridade": resultado["prioridade"],
        "status": "Aberto",
        "sla_horas": resultado.get(
            "sla_horas", SLA_HORAS[resultado["prioridade"]]
        ),
        "confianca_categoria": resultado["confianca"],
        "origem_triagem": "triagem-ia",
        "descricao": texto.strip(),
    }


def exportar_csv_relatorio(registros: list[dict]) -> str:
    """Exporta registros classificados no contrato CSV do relatório."""
    saida = StringIO(newline="")
    escritor = csv.DictWriter(
        saida, fieldnames=COLUNAS_RELATORIO, delimiter=";"
    )
    escritor.writeheader()
    for registro in registros:
        escritor.writerow(
            {coluna: registro.get(coluna, "") for coluna in COLUNAS_RELATORIO}
        )
    return saida.getvalue()


def avaliar(df: pd.DataFrame) -> dict:
    """Métricas reais no conjunto de teste oficial (657 chamados).

    Treina só no conjunto de treino (1.572) e avalia no de teste,
    sem vazamento. Prioridade não tem métrica: é regra, sem rótulo
    no dataset para medir.
    """
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    treino = df[df["conjunto"] == "treino"]
    teste = df[df["conjunto"] == "teste"]
    modelo = pipeline().fit(treino["texto"], treino["categoria_original"])
    pred = modelo.predict(teste["texto"])
    rotulos = list(modelo.classes_)
    relatorio = classification_report(
        teste["categoria_original"], pred, labels=rotulos,
        output_dict=True, zero_division=0,
    )
    resultado = {
        "dataset": "Classification of IT Support Tickets (Zenodo, CC BY 4.0)",
        "doi": "10.5281/zenodo.7648117",
        "amostras_total": int(len(df)),
        "amostras_treino": int(len(treino)),
        "amostras_teste": int(len(teste)),
        "categorias": rotulos,
        "acuracia": round(float(accuracy_score(teste["categoria_original"], pred)), 4),
        "precisao_macro": round(float(precision_score(
            teste["categoria_original"], pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(
            teste["categoria_original"], pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(
            teste["categoria_original"], pred, average="macro", zero_division=0)), 4),
        "f1_ponderado": round(float(f1_score(
            teste["categoria_original"], pred, average="weighted", zero_division=0)), 4),
        "por_categoria": {
            rotulo: {
                "precisao": round(float(relatorio[rotulo]["precision"]), 4),
                "recall": round(float(relatorio[rotulo]["recall"]), 4),
                "f1": round(float(relatorio[rotulo]["f1-score"]), 4),
                "suporte_teste": int(relatorio[rotulo]["support"]),
            }
            for rotulo in rotulos
        },
        "matriz_confusao": confusion_matrix(
            teste["categoria_original"], pred, labels=rotulos
        ).tolist(),
        "prioridade": "regra de impacto, sem rótulo no dataset e sem métrica",
    }
    METRICAS.write_text(
        json.dumps(resultado, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return resultado


def main():
    if len(sys.argv) < 2:
        print("Uso: python triagem.py \"texto do chamado\"")
        print("     python triagem.py \"texto do chamado\" --csv")
        print("     python triagem.py --avaliar")
        sys.exit(1)

    df = carregar_dados()

    if sys.argv[1] == "--avaliar":
        r = avaliar(df)
        print(f"Dataset: {r['dataset']} (DOI {r['doi']})")
        print(f"Treino: {r['amostras_treino']} · Teste: {r['amostras_teste']} chamados reais")
        print(f"Acurácia (categoria, teste): {r['acuracia']}")
        print(f"F1 macro: {r['f1_macro']} · F1 ponderado: {r['f1_ponderado']}")
        print("Prioridade: regra de impacto, sem métrica (dataset sem rótulo).")
        print(f"Registro completo em {METRICAS}")
        return

    exportar_csv = "--csv" in sys.argv[1:]
    texto = " ".join(arg for arg in sys.argv[1:] if arg != "--csv")
    if not texto.strip():
        print("Uso: python triagem.py \"texto do chamado\" [--csv]")
        sys.exit(1)
    modelo = treinar(df)
    resultado = classificar(texto, modelo)

    if exportar_csv:
        print(exportar_csv_relatorio([registro_para_relatorio(texto, resultado)]), end="")
        return

    print(f"Categoria:  {resultado['categoria']} "
          f"({resultado['categoria_original']}, confiança {resultado['confianca']})")
    print(f"Prioridade: {resultado['prioridade']} (regra de impacto)")
    print(f"SLA:        {resultado['sla']}")
    print(f"Sugestão:   {resultado['sugestao']}")


if __name__ == "__main__":
    main()
