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


modelos, df = carregar_modelos()

exemplos = df["texto"].tolist()
exemplo = st.selectbox(
    "Ou escolha um chamado de exemplo:",
    [""] + exemplos,
    format_func=lambda t: "— Escolha —" if not t else t[:90] + ("..." if len(t) > 90 else ""),
)

texto = st.text_area(
    "Texto do chamado:",
    value=exemplo,
    height=120,
    placeholder="Ex.: A internet do setor caiu e ninguém consegue acessar os sistemas.",
)

if st.button("Classificar chamado", type="primary"):
    if not texto.strip():
        st.warning("Escreva ou escolha um chamado primeiro.")
    else:
        resultado = classificar(texto, modelos)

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
        "Dois classificadores treinados com TF-IDF + Regressão Logística "
        "(scikit-learn) sobre uma base de exemplos de chamados em português. "
        "A categoria define a sugestão de primeira resposta e a prioridade "
        "define a meta de SLA, seguindo práticas de gestão de serviços (ITIL)."
    )

st.caption("Base de exemplos sintética, em português, criada para demonstração.")
