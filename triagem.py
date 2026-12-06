"""
Triagem inteligente de chamados de suporte N2 com IA.

Classifica um chamado em categoria e prioridade, sugere uma primeira
resposta e indica a meta de SLA — tudo a partir do texto que o usuário
escreveu ao abrir o chamado.

Como funciona
------------
Dois classificadores treinados com TF-IDF + Regressão Logística
(scikit-learn) sobre uma base de exemplos em português:
  - categoria: Rede, Acesso, Software, Hardware ou Impressão
  - prioridade: Alta, Média ou Baixa (modelo + regras explícitas de impacto,
    como "todo o setor parado" ou "audiência hoje" — na triagem real, o
    impacto pesa tanto quanto o texto do chamado)

Uso (linha de comando)
-----------------------
    python triagem.py "A internet do setor caiu e ninguém consegue trabalhar"

    python triagem.py --avaliar   # mostra a acurácia média em validação cruzada (5 folds)
    python triagem.py "texto do chamado" --csv  # imprime o CSV para o relatório
"""

import csv
from datetime import datetime
from io import StringIO
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import FeatureUnion, Pipeline

BASE_DIR = Path(__file__).resolve().parent
DADOS = BASE_DIR / "dados" / "chamados_exemplo.csv"

# Sugestão de primeira resposta por categoria.
SUGESTOES = {
    "Rede": (
        "Verificar link, switch e DHCP do setor; testar outro ponto de rede "
        "e confirmar se o problema atinge um usuário ou todo o setor."
    ),
    "Acesso": (
        "Confirmar o usuário no Active Directory, verificar bloqueio, grupos "
        "de acesso e validade de senha/certificado."
    ),
    "Software": (
        "Reproduzir o erro, registrar a mensagem exata e verificar versão, "
        "atualizações recentes e logs do sistema."
    ),
    "Hardware": (
        "Fazer diagnóstico físico (cabos, fonte, memória), testar com outro "
        "equipamento e avaliar necessidade de troca."
    ),
    "Impressão": (
        "Verificar fila de impressão, status da impressora na rede, toner e "
        "atolamento de papel."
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

# Sinais de impacto/urgência que ajustam a prioridade do modelo.
# Na triagem real, o impacto (quantas pessoas paradas, audiência hoje)
# pesa tanto quanto o texto do chamado — por isso a prioridade é híbrida:
# modelo de ML + regras explícitas e auditáveis.
SINAIS_ALTA = [
    "ninguém consegue", "todo o setor", "toda a sala", "prédio inteiro",
    "anexo inteiro", "audiência", "não consigo trabalhar", "urgente",
    "parado", "parada", "sem rede", "fora do ar", "bloquead", "tela azul",
    "erro 500", "não consigo acessar", "não consigo entrar", "venceu",
    "vencido", "desliga sozinho", "reinicia sozinho", "não liga",
    "apitando", "cheiro de queimado",
]
SINAIS_BAIXA = [
    "configurar", "instalar", "criar usuário", "criar login", "trocar",
    "cadastrar", "quando puder", "preciso de outro", "atualizar o office",
    "assinatura de e-mail",
]


def ajustar_prioridade(texto: str, prioridade_ml: str) -> str:
    """Ajusta a prioridade do modelo com sinais explícitos de impacto."""
    t = texto.lower()
    if any(s in t for s in SINAIS_ALTA):
        return "Alta"
    if any(s in t for s in SINAIS_BAIXA) and prioridade_ml != "Alta":
        return "Baixa"
    return prioridade_ml


def carregar_dados(caminho=DADOS) -> pd.DataFrame:
    df = pd.read_csv(caminho)
    df["texto"] = df["titulo"] + ". " + df["descricao"]
    return df


def pipeline():
    """TF-IDF de palavras (1-2 grams) + caracteres (3-5 grams) + Regressão Logística."""
    return Pipeline([
        ("features", FeatureUnion([
            ("palavras", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("caracteres", TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ])),
        ("clf", LogisticRegression(max_iter=1000)),
    ])


def treinar(df: pd.DataFrame):
    """Treina os dois classificadores e devolve (modelo_categoria, modelo_prioridade)."""
    modelo_categoria = pipeline()
    modelo_categoria.fit(df["texto"], df["categoria"])

    modelo_prioridade = pipeline()
    modelo_prioridade.fit(df["texto"], df["prioridade"])

    return modelo_categoria, modelo_prioridade


def classificar(texto: str, modelos) -> dict:
    """Classifica um chamado e devolve categoria, prioridade, confiança, sugestão e SLA."""
    modelo_categoria, modelo_prioridade = modelos

    categoria = modelo_categoria.predict([texto])[0]
    probas = modelo_categoria.predict_proba([texto])[0]
    confianca = float(probas.max())

    prioridade_ml = str(modelo_prioridade.predict([texto])[0])
    prioridade = ajustar_prioridade(texto, prioridade_ml)

    return {
        "categoria": str(categoria),
        "prioridade": str(prioridade),
        "confianca": round(confianca, 2),
        "sugestao": SUGESTOES[str(categoria)],
        "sla": SLA[str(prioridade)],
        "sla_horas": SLA_HORAS[str(prioridade)],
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
    """Acurácia média em validação cruzada (5 folds).

    Categoria: modelo puro. Prioridade: modelo + ajuste híbrido por sinais
    de impacto (as regras são fixas, não aprendidas — sem vazamento).
    """
    from sklearn.metrics import accuracy_score

    acuracia_categoria = cross_val_score(
        pipeline(), df["texto"], df["categoria"], cv=5
    ).mean()

    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    acertos = []
    for treino_idx, teste_idx in skf.split(df, df["prioridade"]):
        modelo = pipeline().fit(
            df["texto"].iloc[treino_idx], df["prioridade"].iloc[treino_idx]
        )
        pred_ml = modelo.predict(df["texto"].iloc[teste_idx])
        pred = [
            ajustar_prioridade(texto, p)
            for texto, p in zip(df["texto"].iloc[teste_idx], pred_ml)
        ]
        acertos.append(accuracy_score(df["prioridade"].iloc[teste_idx], pred))

    return {
        "categoria": round(float(acuracia_categoria), 2),
        "prioridade": round(sum(acertos) / len(acertos), 2),
        "amostras": len(df),
    }


def main():
    if len(sys.argv) < 2:
        print("Uso: python triagem.py \"texto do chamado\"")
        print("     python triagem.py \"texto do chamado\" --csv")
        print("     python triagem.py --avaliar")
        sys.exit(1)

    df = carregar_dados()

    if sys.argv[1] == "--avaliar":
        resultado = avaliar(df)
        print(f"Acurácia média 5-fold (categoria):  {resultado['categoria']}")
        print(f"Acurácia média 5-fold (prioridade): {resultado['prioridade']}")
        print(f"Amostras na base: {resultado['amostras']}")
        return

    exportar_csv = "--csv" in sys.argv[1:]
    texto = " ".join(arg for arg in sys.argv[1:] if arg != "--csv")
    if not texto.strip():
        print("Uso: python triagem.py \"texto do chamado\" [--csv]")
        sys.exit(1)
    modelos = treinar(df)
    resultado = classificar(texto, modelos)

    if exportar_csv:
        print(exportar_csv_relatorio([registro_para_relatorio(texto, resultado)]), end="")
        return

    print(f"Categoria:  {resultado['categoria']} (confiança {resultado['confianca']})")
    print(f"Prioridade: {resultado['prioridade']}")
    print(f"SLA:        {resultado['sla']}")
    print(f"Sugestão:   {resultado['sugestao']}")


if __name__ == "__main__":
    main()
