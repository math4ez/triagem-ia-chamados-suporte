"""
Baixa e prepara o dataset público real usado pela triagem.

Fonte: "Classification of IT Support Tickets", publicado no Zenodo
sob CC BY 4.0. DOI: 10.5281/zenodo.7648117
https://zenodo.org/records/7648117

São 2.229 chamados reais anonimizados de suporte de TI (1.572 de
treino e 657 de teste, na divisão oficial), rotulados em 7 categorias:
Active Directory, Computer-Services, EOL, Fileservice, O365, Software
e Support general. Os textos já vêm anonimizados pela fonte (marcadores
como [NAME], [COMPANY] e [LOCATION]) e são majoritariamente em inglês.
Não há rótulo de prioridade no dataset.

Este script baixa APENAS os quatro CSVs oficiais (X_train.csv,
X_test.csv, y_train.csv e y_test.csv), confere o MD5 de cada um,
junta textos e rótulos pelo id, anonimiza eventuais URLs, e-mails e
números longos restantes e grava dados/chamados_reais.csv localmente
(ignorado pelo Git). Nenhum arquivo executável do registro é baixado
ou executado, e nenhum chamado real é versionado neste repo.

Uso:
    python dados/preparar_dados.py
"""

import hashlib
import re
import sys
import urllib.request
from pathlib import Path

import pandas as pd

BASE_URL = "https://zenodo.org/api/records/7648117/files"
# MD5 dos arquivos oficiais, conferidos no download de 09/12/2026.
ARQUIVOS = {
    "X_train.csv": "0a79f0c2f95fcdb407f24b2c0ad7f7d1",
    "X_test.csv": "02328c4e09a78a41acb22ce17e6e0312",
    "y_train.csv": "90876921486a26a67bc1976da87305d9",
    "y_test.csv": "2f054c0e3d8cbbbd76adf30d13a7710a",
}
BASE_DIR = Path(__file__).resolve().parent
BRUTOS = BASE_DIR / "brutos"
SAIDA = BASE_DIR / "chamados_reais.csv"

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


def baixar(nome: str, md5_esperado: str) -> Path:
    BRUTOS.mkdir(parents=True, exist_ok=True)
    destino = BRUTOS / nome
    if destino.exists() and hashlib.md5(destino.read_bytes()).hexdigest() == md5_esperado:
        print(f"Arquivo já baixado e íntegro: {destino}")
        return destino
    url = f"{BASE_URL}/{nome}/content"
    print(f"Baixando {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "triagem-ia-chamados-suporte/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(destino, "wb") as f:
        while True:
            bloco = resp.read(1024 * 256)
            if not bloco:
                break
            f.write(bloco)
    md5 = hashlib.md5(destino.read_bytes()).hexdigest()
    if md5 != md5_esperado:
        destino.unlink(missing_ok=True)
        raise SystemExit(
            f"MD5 de {nome} não confere (esperado {md5_esperado}, obtido {md5}). "
            "Arquivo descartado; tente novamente."
        )
    print(f"Download ok, MD5 confere: {nome}")
    return destino


def anonimizar(texto: str) -> str:
    """Remove identificadores residuais: URLs, e-mails e números longos.
    A fonte já anonimiza nomes, empresas e locais com marcadores."""
    texto = re.sub(r"https?://\S+|www\.\S+", " URL ", texto, flags=re.I)
    texto = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", " EMAIL ", texto)
    texto = re.sub(r"\b\d{7,}\b", " NUMERO ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def preparar_conjunto(nome_x: str, nome_y: str, conjunto: str) -> pd.DataFrame:
    textos = pd.read_csv(BRUTOS / nome_x)
    rotulos = pd.read_csv(BRUTOS / nome_y)
    df = textos.merge(rotulos, on="id", how="inner", validate="one_to_one")
    if len(df) != len(textos) or len(df) != len(rotulos):
        raise SystemExit(f"Ids de {nome_x} e {nome_y} não batem; preparação abortada.")
    df = pd.DataFrame({
        "id": df["id"],
        "texto": df["text"].fillna("").map(anonimizar),
        "categoria_original": df["category_truth"],
        "categoria": df["category_truth"].map(CATEGORIAS),
        "conjunto": conjunto,
        "fonte": "zenodo_7648117_ccby4",
    })
    if df["categoria"].isna().any():
        desconhecidas = sorted(df.loc[df["categoria"].isna(), "categoria_original"].unique())
        raise SystemExit(f"Categorias desconhecidas no dataset: {desconhecidas}")
    return df[df["texto"].str.len() >= 5].reset_index(drop=True)


def main():
    for nome, md5 in ARQUIVOS.items():
        baixar(nome, md5)
    treino = preparar_conjunto("X_train.csv", "y_train.csv", "treino")
    teste = preparar_conjunto("X_test.csv", "y_test.csv", "teste")
    df = pd.concat([treino, teste], ignore_index=True)
    df.to_csv(SAIDA, index=False)
    print(f"Gravado {SAIDA}: {len(df)} chamados "
          f"({len(treino)} treino / {len(teste)} teste)")
    print(df["categoria_original"].value_counts().to_dict())
    print("Agora rode: python triagem.py --avaliar")


if __name__ == "__main__":
    sys.exit(main())
