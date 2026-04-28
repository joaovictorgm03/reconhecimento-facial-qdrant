import streamlit as st
import numpy as np
from PIL import Image
import tempfile
import os

from src.embeddings import generate_embedding
from src.qdrant_manager import QdrantFaceManager

st.set_page_config(page_title="Reconhecimento Facial com Qdrant", page_icon="👤", layout="wide")

# Inicializa o gerenciador (cache para não reconectar a cada interação)
@st.cache_resource
def get_manager():
    return QdrantFaceManager()

manager = get_manager()

# Sidebar
st.sidebar.title("⚙️ Configurações")
threshold = st.sidebar.slider(
    "Limiar de similaridade (cosseno)",
    min_value=0.0, max_value=1.0, value=0.65, step=0.01,
    help="Acima desse valor consideramos a mesma pessoa"
)
st.sidebar.metric("Rostos cadastrados", manager.count())

if st.sidebar.button("🗑️ Limpar base de dados"):
    manager.delete_collection()
    st.sidebar.success("Base limpa!")
    st.rerun()

# Layout principal
st.title("👤 Reconhecimento Facial com Qdrant")
st.markdown("Demonstração de busca por **similaridade de cosseno** em embeddings faciais")

tab1, tab2, tab3 = st.tabs(["📥 Cadastrar", "🔍 Reconhecer", "📋 Listar"])

# ===== TAB 1: CADASTRO =====
with tab1:
    st.header("Cadastrar nova pessoa")
    col1, col2 = st.columns(2)

    with col1:
        name = st.text_input("Nome da pessoa")
        uploaded = st.file_uploader(
            "Foto do rosto",
            type=["jpg", "jpeg", "png"],
            key="upload_register"
        )

        if uploaded and name and st.button("Cadastrar", type="primary"):
            with st.spinner("Processando..."):
                # Salva temporariamente
                with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                    tmp.write(uploaded.getvalue())
                    tmp_path = tmp.name

                embedding = generate_embedding(tmp_path)
                os.unlink(tmp_path)

                if embedding is not None:
                    point_id = manager.add_face(embedding, name)
                    st.success(f"✅ {name} cadastrado(a)! ID: {point_id[:8]}...")
                    st.info(f"Vetor gerado: {len(embedding)} dimensões, normalizado")
                else:
                    st.error("❌ Não foi possível detectar um rosto na imagem.")

    with col2:
        if uploaded:
            st.image(uploaded, caption="Imagem enviada", use_column_width=True)

# ===== TAB 2: RECONHECIMENTO =====
with tab2:
    st.header("Reconhecer pessoa")
    col1, col2 = st.columns(2)

    with col1:
        test_image = st.file_uploader(
            "Foto para reconhecer",
            type=["jpg", "jpeg", "png"],
            key="upload_recognize"
        )

        if test_image and st.button("Reconhecer", type="primary"):
            with st.spinner("Buscando rostos similares..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                    tmp.write(test_image.getvalue())
                    tmp_path = tmp.name

                embedding = generate_embedding(tmp_path)
                os.unlink(tmp_path)

                if embedding is not None:
                    results = manager.search_face(embedding, top_k=3)

                    if results:
                        best = results[0]
                        if best["score"] >= threshold:
                            st.success(f"✅ Reconhecido: **{best['name']}**")
                        else:
                            st.warning(f"⚠️ Pessoa não identificada com confiança suficiente")

                        st.subheader("Top 3 resultados (similaridade de cosseno)")
                        for i, r in enumerate(results, 1):
                            color = "🟢" if r["score"] >= threshold else "🔴"
                            st.markdown(f"{color} **{i}. {r['name']}** — Score: `{r['score']:.4f}`")
                            st.progress(float(r["score"]))
                    else:
                        st.warning("Nenhum rosto cadastrado ainda.")
                else:
                    st.error("❌ Nenhum rosto detectado na imagem.")

    with col2:
        if test_image:
            st.image(test_image, caption="Imagem de teste", use_column_width=True)

# ===== TAB 3: LISTAGEM =====
with tab3:
    st.header("Pessoas cadastradas")
    faces = manager.list_all_faces()
    if faces:
        for f in faces:
            st.markdown(f"- **{f['name']}** (ID: `{f['id'][:8]}...`)")
    else:
        st.info("Nenhuma pessoa cadastrada ainda.")