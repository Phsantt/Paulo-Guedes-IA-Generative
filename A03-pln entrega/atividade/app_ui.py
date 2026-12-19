from pathlib import Path
import joblib
import spacy
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="Triagem de suporte", page_icon="")


@st.cache_resource
def carregar_modelos():
    modelo_cat = joblib.load(BASE_DIR / "modelo_triagem_categoria.pkl")
    modelo_resp = joblib.load(BASE_DIR / "modelo_triagem_responsavel.pkl")
    return modelo_cat, modelo_resp


@st.cache_resource
def carregar_nlp():
    return spacy.load("pt_core_news_sm")


try:
    modelo_categoria, modelo_responsavel = carregar_modelos()
    nlp = carregar_nlp()
except Exception as e:
    st.error(
        "Erro ao carregar modelos ou spaCy. Execute primeiro 'model-creator.py' "
        "e confirme o modelo 'pt_core_news_sm'."
    )
    st.caption(f"Detalhes: {e}")
    st.stop()


def analisar_chamado(texto_usuario: str):
    doc = nlp(texto_usuario)
    entidades = [(ent.text, ent.label_) for ent in doc.ents]

    texto_limpo = " ".join(
        token.lemma_.lower()
        for token in doc
        if not token.is_punct and not token.is_space and token.is_alpha
    )

    categoria_predita = modelo_categoria.predict([texto_limpo])[0]
    responsavel_predito = modelo_responsavel.predict([texto_limpo])[0]

    conf_cat = (
        max(modelo_categoria.predict_proba([texto_limpo])[0]) * 100
        if hasattr(modelo_categoria, "predict_proba")
        else None
    )
    conf_resp = (
        max(modelo_responsavel.predict_proba([texto_limpo])[0]) * 100
        if hasattr(modelo_responsavel, "predict_proba")
        else None
    )

    return categoria_predita, conf_cat, responsavel_predito, conf_resp, entidades


st.title("Triagem de suporte")
st.markdown("Descreva o problema em poucas palavras.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ex: O servidor AWS parou de responder..."):
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    categoria, conf_cat, responsavel, conf_resp, ents = analisar_chamado(prompt)

    conf_cat_txt = f"{conf_cat:.2f}%" if conf_cat is not None else "N/D"
    conf_resp_txt = f"{conf_resp:.2f}%" if conf_resp is not None else "N/D"

    resposta_md = f"""
- **Análise do Chamado:**
- **Categoria:** `{categoria}` (confiança: `{conf_cat_txt}`)
- **Responsável:** `{responsavel}` (confiança: `{conf_resp_txt}`)
"""

    if ents:
        resposta_md += "\n\n**Entidades Detectadas:**"
        for ent in ents:
            resposta_md += f"\n- *{ent[0]}* ({ent[1]})"

    acoes = {
        "Infraestrutura": "Encaminhando para equipe N2 - SysAdmin.",
        "Acesso": "Verificando logs de autenticação e AD.",
        "Hardware": "Abrindo ordem de serviço para suporte de campo.",
        "Software": "Verificando disponibilidade de licenças.",
    }
    resposta_md += f"\n\n⚙️ **Ação:** {acoes.get(categoria, 'Triagem manual necessária.')}"

    with st.chat_message("assistant"):
        st.markdown(resposta_md)
    st.session_state.messages.append({"role": "assistant", "content": resposta_md})