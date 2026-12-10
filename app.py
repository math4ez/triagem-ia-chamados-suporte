"""Interface web da triagem inteligente de chamados (Streamlit).

Execute com:
    streamlit run app.py
"""

import streamlit as st

from triagem import (
    carregar_dados,
    classificar,
    exportar_csv_relatorio,
    registro_para_relatorio,
    treinar,
)

st.set_page_config(page_title="Triagem IA — Chamados de Suporte", page_icon="🎫")

st.title("🎫 Triagem inteligente de chamados")
st.write(
    "Cole o texto de um chamado de suporte e a IA classifica a categoria, "
    "a prioridade, sugere a primeira resposta e indica a meta de SLA."
)


@st.cache_resource
def carregar_modelos():
    df = carregar_dados()
    return treinar(df), df


modelo, df = carregar_modelos()

exemplos = [
    "I cannot log on, my password is not accepted and the account seems locked.",
    "Outlook is not synchronizing and Teams keeps asking for credentials.",
    "Please install the new version of the accounting software.",
]
exemplo = st.selectbox(
    "Ou escolha um chamado de exemplo:",
    [""] + exemplos,
    format_func=lambda t: "— Escolha —" if not t else t,
)

texto = st.text_area(
    "Texto do chamado:",
    value=exemplo,
    height=120,
    placeholder="Ex.: Outlook is not synchronizing and Teams keeps asking for credentials.",
)

if st.button("Classificar chamado", type="primary"):
    if not texto.strip():
        st.warning("Escreva ou escolha um chamado primeiro.")
    else:
        resultado = classificar(texto, modelo)

        col1, col2, col3 = st.columns(3)
        col1.metric("Categoria", resultado["categoria"])
        col2.metric("Prioridade", resultado["prioridade"])
        col3.metric("Confiança", f'{resultado["confianca"]:.0%}')

        st.subheader("Sugestão de primeira resposta")
        st.info(resultado["sugestao"])

        st.subheader("Meta de SLA")
        st.success(resultado["sla"])

        st.subheader("Continuar no relatório")
        st.write(
            "Baixe o chamado classificado no CSV padronizado e envie o arquivo "
            "ao projeto Relatório automático de chamados para gerar os indicadores."
        )
        csv_relatorio = exportar_csv_relatorio(
            [registro_para_relatorio(texto, resultado)]
        )
        st.download_button(
            "Baixar CSV para o relatório",
            data=csv_relatorio.encode("utf-8-sig"),
            file_name="chamado-triado.csv",
            mime="text/csv",
        )
        st.link_button(
            "Abrir demo do relatório",
            "https://math4ez.github.io/Portfolio-PRINCIPAL/relatorio-chamados/",
        )

with st.expander("Como funciona"):
    st.write(
        "Classificador de categoria treinado com TF-IDF + Regressão "
        "Logística balanceada (scikit-learn) em 1.572 chamados reais "
        "anonimizados do dataset público Classification of IT Support "
        "Tickets (Zenodo, CC BY 4.0), avaliado em 657 chamados de teste: "
        "acurácia 0,8052 e F1 macro 0,7827 nas 7 categorias. A prioridade "
        "não vem do dataset (sem rótulo): é definida só por regras de "
        "impacto. A categoria define a sugestão de primeira resposta e a "
        "prioridade define a meta de SLA (ITIL)."
    )

st.caption("Base real pública: 2.229 chamados anonimizados (Zenodo, CC BY 4.0), majoritariamente em inglês. Prioridade por regra de impacto, sem métrica.")
