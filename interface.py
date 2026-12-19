#Etapa 1: importando os módulos que iremos utilizar 
from pathlib import Path 
import joblib
import matplotlib.pyplot as plt
import pandas as pd 
import streamlit as st 

#Etapa 2: configuração da página
st.set_page_config(page_title="Previsão churn", page_icon="🦋", layout="wide")
st.title("Previsão Churn")
st.caption("analise um cliente ou uma lista de clientes.")

#carregamento do modelo de cache
@st.cache_resource
def carregar_modelo():
    caminho = Path(__file__).parent/"modelo_churn_v1.pk1" #localiza o arquivo
    try:
        return joblib.load(caminho) #tenta carregar um modelo treinado
    except Exception as erro: #não deu certo: lançamento de excessão
        st.error (f"modelo não encontrado ou inválido:{erro}") #exige msg de erro
        st.stop()

modelo = carregar_modelo() #executa a função e atribui o modelo á variável

#cria os botões de seleção de analise ou em lote
opcao = st.radio(
    "Escolha uma opção",
    ["Previsão individual", "Analise em lote"],
    horizontal=True)

if opcao == "Previsão individual": #bloco quando usuario escolhe opç indv
    st.subheader("Previsão individual") # cabeçalho da seção
    col1, col2, col3, col4, col5 = st.columns(5) #cria 5 colunas

    with col1:
        tempo_contrato = st.number_input("Tempo de contrato (meses)", 1, 60,12)
    with col2:
        valor_mensal= st.number_input("Valor_mensal (R$)", 20.0,150.0,50.0)
    with col3: 
        reclamacoes = st.number_input("Número de reclamações:",0,10,0)
    with col4:
        nota_satisfacao = st.number_input("Satisfação:",1,5,3)
    with col5:
        chamados_suporte = st.number_input("chamados:", 0,10,10)

        #disparar a previsão quando o botão analisar risco for clicado
    if st.button("Analisar risco", type="primary"):
        cliente = pd.DataFrame([{
            "tempo_contrato": tempo_contrato,
            "valor_mensal": valor_mensal,
            "reclamacoes": reclamacoes,
            "nota_satisfacao": nota_satisfacao,
            "chamados_suporte": chamados_suporte,
            }])
 
 #calculo probabilidade
        probabilidade = modelo.predict_proba(cliente)[0,1]
        st.divider() #desenha uma linha separadora

        if probabilidade >= 0.7:
            st.error(f"Alto risco de cancelamento ({probabilidade:.1%})")
        elif probabilidade>= 0.3:
            st.warning(f"Risco moderado de cancelamento ({probabilidade:.1%})")
        else:
            st.success(f"Baixo risco de cancelamento ({probabilidade:.1%})")
        
#caso a analise em lote seja selecionada
else:
    st.subheader("📊 Análise em lote")
    st.write("Envie um CSV com as cinco colunas utilizadas pelo modelo.")

    arquivo = st.file_uploader(
        "Escolha um arquivo",
        type=["csv"]
    )

    # Botão para fazer a análise
    if st.button("🔍 Fazer análise", type="primary"):

        if arquivo is None:
            st.warning("Escolha um arquivo CSV antes de fazer a análise.")

        else:
            try:
                # Ler o arquivo CSV
                df_clientes = pd.read_csv(arquivo)

                # Colunas utilizadas pelo modelo
                colunas = [
                    "tempo_contrato",
                    "valor_mensal",
                    "reclamacoes",
                    "nota_satisfacao",
                    "chamados_suporte"
                ]

                # Verificar se existem colunas faltantes
                faltantes = [
                    coluna
                    for coluna in colunas
                    if coluna not in df_clientes.columns
                ]

                if faltantes:
                    st.error(
                        "Colunas faltantes: " + ", ".join(faltantes)
                    )

                elif df_clientes.empty:
                    st.warning("Arquivo vazio.")

                else:
                    # Fazer a previsão
                    probabilidades = modelo.predict_proba(
                        df_clientes[colunas]
                    )[:, 1]

                    # Adicionar probabilidade de churn
                    df_clientes["probabilidade de churn (%)"] = (
                        probabilidades * 100
                    ).round(2)

                    # Função para classificar o risco
                    def classificar_risco(probabilidade):
                        if probabilidade < 0.30:
                            return "Baixo risco"
                        elif probabilidade < 0.70:
                            return "Risco moderado"
                        else:
                            return "Alto risco"

                    # Criar a segmentação
                    df_clientes["segmento de risco"] = [
                        classificar_risco(probabilidade)
                        for probabilidade in probabilidades
                    ]

                    # Mostrar quantidade de clientes por segmento
                    st.subheader("📌 Segmentação dos clientes")

                    quantidade_risco = (
                        df_clientes["segmento de risco"]
                        .value_counts()
                        .reindex(
                            [
                                "Baixo risco",
                                "Risco moderado",
                                "Alto risco"
                            ],
                            fill_value=0
                        )
                    )

                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.metric(
                            "🟢 Baixo risco",
                            quantidade_risco["Baixo risco"]
                        )

                    with col2:
                        st.metric(
                            "🟡 Risco moderado",
                            quantidade_risco["Risco moderado"]
                        )

                    with col3:
                        st.metric(
                            "🔴 Alto risco",
                            quantidade_risco["Alto risco"]
                        )

                    # Gráfico de barras
                    st.subheader("📊 Clientes por nível de risco")

                    grafico = pd.DataFrame({
                        "Quantidade de clientes": quantidade_risco
                    })

                    st.bar_chart(grafico)

                    # Mostrar tabela final
                    st.subheader("📋 Resultado da análise")

                    st.dataframe(
                        df_clientes,
                        use_container_width=True
                    )

            except Exception as erro:
                st.error(
                    f"Erro ao processar o arquivo: {erro}"
                )









