import streamlit as st
import pandas as pd
import subprocess
import sys
import os
import json


from pathlib import Path
from uuid import uuid4

# Adição de Inteligência artificial para o assistente
from intelligence import render_assistente

# ==========================================
# CONFIGURACOES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
AGENT = BASE_DIR / "cnn_research_agent.py"
RESULTS = BASE_DIR / "resultados"
DATASET = BASE_DIR / "dataset"

st.set_page_config(
    page_title="CNN Research Agent",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================
# ESTILIZACAO
# ==========================================

st.markdown(
    """
<style>

.stApp {
    background-color: #0b1120;
    color: #e2e8f0;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stMetric"] {
    background-color: #111827;
    border: 1px solid #263449;
    padding: 20px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #22d3ee;
}

.stButton > button {
    background-color: #0891b2;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: bold;
    width: 100%;
}

.stButton > button:hover {
    background-color: #0e7490;
    color: white;
}

h1, h2, h3 {
    color: #e2e8f0;
}

</style>
""",
    unsafe_allow_html=True,
)


# ==========================================
# ESTADO DA APLICACAO
# ==========================================

if "resultado" not in st.session_state:
    st.session_state.resultado = None

if "pasta_resultado" not in st.session_state:
    st.session_state.pasta_resultado = None

if "logs" not in st.session_state:
    st.session_state.logs = ""

if "dataset_resultado" not in st.session_state:
    st.session_state.dataset_resultado = None


# ==========================================
# COMUNICACAO COM O AGENTE
# ==========================================


def executar_agente(argumentos, timeout=600):

    if not AGENT.exists():
        raise FileNotFoundError("O arquivo cnn_research_agent.py nao foi encontrado.")

    comando = [sys.executable, str(AGENT)] + argumentos

    ambiente = os.environ.copy()
    ambiente["PYTHONIOENCODING"] = "utf-8"

    processo = subprocess.run(
        comando,
        cwd=str(BASE_DIR),
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        env=ambiente,
        timeout=timeout,
    )

    logs = processo.stdout + "\n" + processo.stderr

    st.session_state.logs = logs

    if processo.returncode != 0:
        raise RuntimeError(logs)

    return logs


def pesquisar(consulta, limite, quantidade_pdfs):

    pasta = RESULTS / uuid4().hex

    executar_agente(
        [
            "--limite",
            str(limite),
            "--pdf",
            str(quantidade_pdfs),
            "--saida",
            str(pasta),
            "--",
            consulta,
        ]
    )

    arquivo = pasta / "resultado.json"

    with arquivo.open("r", encoding="utf-8") as f:
        resultado = json.load(f)

    st.session_state.pasta_resultado = pasta

    return resultado


# ==========================================
# BARRA LATERAL
# ==========================================

with st.sidebar:

    st.title("🧠 CNN Agent")
    st.caption("Scientific Research Intelligence")

    st.divider()

    st.subheader("Configurações")

    limite = st.slider("Artigos por fonte", min_value=5, max_value=50, value=15, step=5)

    quantidade_pdfs = st.slider("PDFs para análise", min_value=0, max_value=10, value=0)

    st.caption("A leitura de PDFs aumenta o tempo de pesquisa.")

    st.divider()

    st.subheader("Fontes científicas")

    st.write("🔹 arXiv")
    st.write("🔹 OpenAlex")
    st.write("🔹 CIFAR-10 Official Dataset")

    st.divider()

    st.subheader("Sistema")

    if AGENT.exists():
        st.success("Motor de pesquisa conectado")
    else:
        st.error("Motor de pesquisa não encontrado")

    st.caption("Versão 0.2.0 Beta")
    st.caption("Python + Streamlit")


# ==========================================
# CABECALHO
# ==========================================

st.title("🧠 CNN Research Agent")

st.markdown(
    "Pesquisa científica e comparação de "
    "arquiteturas convolucionais utilizando CIFAR-10."
)

st.divider()


# ==========================================
# CAMPO DE PESQUISA
# ==========================================

with st.form("formulario_pesquisa"):

    consulta = st.text_input(
        "O que você deseja pesquisar?",
        value="ResNet DenseNet VGG CIFAR-10",
        placeholder="Digite uma arquitetura ou tema científico...",
    )

    pesquisar_btn = st.form_submit_button(
        "🔎 Iniciar pesquisa científica", use_container_width=True
    )


if pesquisar_btn:

    if not consulta.strip():
        st.warning("Digite uma consulta para pesquisar.")

    else:

        try:

            with st.spinner("Consultando bases científicas e analisando artigos..."):

                st.session_state.resultado = pesquisar(
                    consulta, limite, quantidade_pdfs
                )

            if st.session_state.resultado.get("artigos"):
                st.success("Pesquisa concluída!")
            else:
                st.warning(
                    "Nenhum artigo retornado. " "Verifique a consulta e os logs."
                )

        except subprocess.TimeoutExpired:
            st.error("A pesquisa excedeu o limite de tempo.")

        except Exception as erro:
            st.error(f"Erro durante a pesquisa: {erro}")


# ==========================================
# ASSISTENTE CIENTIFICO INTELIGENTE
# ==========================================

render_assistente(pesquisar=pesquisar, limite=limite, quantidade_pdfs=quantidade_pdfs)

# ==========================================
# INDICADORES
# ==========================================

resultado = st.session_state.resultado or {}

artigos = resultado.get("artigos", [])
candidatos = resultado.get("candidatos", [])

df_artigos = pd.DataFrame(artigos)
df_metricas = pd.DataFrame(candidatos)

arquiteturas = 0

if not df_metricas.empty:
    arquiteturas = df_metricas["arquitetura"].nunique()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Artigos encontrados", len(artigos))
col2.metric("Arquiteturas identificadas", arquiteturas)
col3.metric("Métricas candidatas", len(candidatos))
col4.metric("PDFs consultados", resultado.get("pdfs_tentados", 0))

if resultado.get("pdfs_com_falha", 0):
    st.warning(f'{resultado["pdfs_com_falha"]} PDF(s) ' "não puderam ser processados.")

if resultado:
    st.caption(f'Última consulta: {resultado.get("consulta", "")}')

st.divider()


# ==========================================
# ABAS DA APLICACAO
# ==========================================

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📊 Comparação", "📚 Artigos", "🔬 Evidências", "🖼️ CIFAR-10", "⚙️ Sistema"]
)


# ==========================================
# ABA 1 - COMPARACAO
# ==========================================

with tab1:

    st.subheader("Comparação de arquiteturas CNN")

    if df_metricas.empty:

        st.info(
            "Realize uma pesquisa para visualizar as " "métricas extraídas dos artigos."
        )

    else:

        opcoes = sorted(df_metricas["arquitetura"].unique())

        selecionadas = st.multiselect(
            "Filtrar arquiteturas", options=opcoes, default=opcoes
        )

        df_filtrado = df_metricas[df_metricas["arquitetura"].isin(selecionadas)].copy()

        apenas_teste = st.checkbox("Exibir apenas métricas com teste mencionado")

        if apenas_teste:
            df_filtrado = df_filtrado[df_filtrado["particao"] == "teste mencionado"]

        if df_filtrado.empty:

            st.info("Nenhuma métrica corresponde aos filtros.")

        else:

            df_filtrado = df_filtrado.sort_values(
                "acuracia_equivalente_pct", ascending=False
            )

            grafico = df_filtrado.groupby("arquitetura")[
                "acuracia_equivalente_pct"
            ].max()

            st.subheader("Maior acurácia candidata por arquitetura")

            st.bar_chart(grafico, color="#22d3ee")

            st.warning(
                "Os valores são candidatos extraídos dos artigos. "
                "Não constituem um ranking científico validado."
            )

            colunas = [
                "arquitetura",
                "variante_mencionada",
                "acuracia_equivalente_pct",
                "particao",
                "ano",
                "artigo",
                "url",
            ]

            tabela = df_filtrado[colunas].rename(
                columns={
                    "arquitetura": "Arquitetura",
                    "variante_mencionada": "Variante",
                    "acuracia_equivalente_pct": "Acurácia (%)",
                    "particao": "Partição",
                    "ano": "Ano",
                    "artigo": "Artigo",
                    "url": "Referência",
                }
            )

            st.dataframe(
                tabela,
                hide_index=True,
                use_container_width=True,
                column_config={"Referência": st.column_config.LinkColumn("Referência")},
            )


# ==========================================
# ABA 2 - ARTIGOS
# ==========================================

with tab2:

    st.subheader("Biblioteca científica")

    if not artigos:

        st.info("Nenhum artigo disponível.")

    else:

        filtro = st.text_input("Filtrar artigos por título", key="filtro_artigos")

        encontrados = 0

        for artigo in artigos:

            titulo = artigo.get("titulo", "Sem título")

            if filtro.lower() not in titulo.lower():
                continue

            encontrados += 1

            with st.expander(titulo):

                col1, col2 = st.columns(2)

                col1.write(f'**Ano:** {artigo.get("ano", "N/A")}')

                col2.write(f'**Fonte:** {artigo.get("fonte", "N/A")}')

                st.markdown("**Resumo científico**")

                st.write(artigo.get("resumo") or "Resumo indisponível.")

                if artigo.get("url"):
                    st.link_button("Acessar artigo original", artigo["url"])

                if artigo.get("pdf_arxiv"):
                    st.link_button("Acessar PDF", artigo["pdf_arxiv"])

                if artigo.get("doi"):
                    st.caption(f'DOI: {artigo["doi"]}')

        st.caption(f"{encontrados} artigo(s) exibido(s).")


# ==========================================
# ABA 3 - EVIDENCIAS CIENTIFICAS
# ==========================================

with tab3:

    st.subheader("Evidências extraídas dos artigos")

    st.caption("Transparência sobre a origem das métricas identificadas.")

    if not candidatos:

        st.info("Nenhuma evidência extraída.")

    else:

        for i, item in enumerate(candidatos, start=1):

            modelo = item["arquitetura"]
            acuracia = item["acuracia_equivalente_pct"]

            with st.expander(f"{i}. {modelo} — {acuracia:.2f}%"):

                st.write(f'**Artigo:** {item["artigo"]}')
                st.write(f'**Origem:** {item["origem"]}')
                st.write(f'**Partição:** {item["particao"]}')

                if item.get("pagina_pdf"):
                    st.write(f'**Página do PDF:** {item["pagina_pdf"]}')

                st.write(
                    f"**Métrica original:** "
                    f'{item["metrica"]} '
                    f'{item["valor_percentual"]}%'
                )

                st.markdown("**Trecho científico identificado:**")
                st.info(item["evidencia"])

                if item.get("url"):
                    st.link_button("Verificar fonte original", item["url"])

                st.caption(item["status"])


# ==========================================
# ABA 4 - DATASET
# ==========================================

with tab4:

    st.subheader("CIFAR-10 Dataset")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Imagens", "60.000")
    c2.metric("Treinamento", "50.000")
    c3.metric("Teste", "10.000")
    c4.metric("Classes", "10")

    classes = [
        "Avião",
        "Automóvel",
        "Pássaro",
        "Gato",
        "Cervo",
        "Cachorro",
        "Sapo",
        "Cavalo",
        "Navio",
        "Caminhão",
    ]

    df_classes = pd.DataFrame({"Classe": classes, "Imagens": [6000] * 10})

    st.subheader("Distribuição oficial das classes")

    st.bar_chart(df_classes.set_index("Classe"), color="#22d3ee")

    st.link_button(
        "Acessar repositório oficial do CIFAR-10",
        "https://cave.cs.toronto.edu/kriz/cifar.html",
    )

    st.divider()

    st.subheader("Verificação local do dataset")

    st.caption(
        "Baixa aproximadamente 162 MB, verifica a "
        "integridade e contabiliza as imagens de teste."
    )

    if st.button("Baixar e verificar CIFAR-10"):

        try:

            with st.spinner("Processando dataset oficial..."):

                executar_agente(["--dataset", "--saida", str(DATASET)], timeout=900)

                arquivo = DATASET / "cifar10_teste.json"

                with arquivo.open("r", encoding="utf-8") as f:
                    st.session_state.dataset_resultado = json.load(f)

            st.success("Dataset verificado com sucesso!")

        except Exception as erro:
            st.error(f"Erro no dataset: {erro}")

    if st.session_state.dataset_resultado:

        st.json(st.session_state.dataset_resultado)


# ==========================================
# ABA 5 - SISTEMA E EXPORTACAO
# ==========================================

with tab5:

    st.subheader("Exportação dos resultados")

    pasta = st.session_state.pasta_resultado

    if pasta:

        arquivos = [
            ("artigos.csv", "Baixar artigos CSV", "text/csv"),
            ("comparacao.csv", "Baixar comparação CSV", "text/csv"),
            ("resultado.json", "Baixar relatório JSON", "application/json"),
        ]

        for nome, descricao, mime in arquivos:

            caminho = pasta / nome

            if caminho.exists():

                st.download_button(
                    label=descricao,
                    data=caminho.read_bytes(),
                    file_name=nome,
                    mime=mime,
                )

        st.caption(f"Resultados armazenados em: {pasta}")

    else:

        st.info("Nenhum resultado disponível para exportação.")

    st.divider()

    st.subheader("Diagnóstico do motor de pesquisa")

    if st.button("Executar testes internos"):

        try:

            executar_agente(["--teste"])

            st.success("Testes internos concluídos.")

        except Exception as erro:

            st.error(str(erro))

    st.subheader("Logs de execução")

    st.code(st.session_state.logs or "Nenhuma execução registrada.", language="text")


# ==========================================
# RODAPE
# ==========================================

st.divider()

st.caption(
    "CNN Research Agent v0.2.0 Beta | " "Scientific Research Intelligence | CIFAR-10"
)
