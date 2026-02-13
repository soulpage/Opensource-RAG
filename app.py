import os
import logging

# SILENCE CHROMADB TELEMETRY ERRORS
os.environ["CHROMA_TELEMETRY_ENABLED"] = "False"
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_DB_ANONYMIZED_TELEMETRY"] = "False"
# Suppress the specific logger that prints the telemetry failure
logging.getLogger("chromadb").setLevel(logging.ERROR)

import streamlit as st
import tempfile
from rag_pipeline import RAGPipeline
import config

# Page configuration
st.set_page_config(
    page_title="Open Source RAG Application",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize session state
if "rag_pipeline" not in st.session_state:
    st.session_state.rag_pipeline = RAGPipeline()
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar
with st.sidebar:
    st.title("🤖 Open Source RAG")
    st.markdown("---")

    # Model selection
    st.subheader("⚙️ Configuration")

    # Check LLM model status
    if st.session_state.rag_pipeline.llm_client.check_connection():
        st.success("✅ LLM Model Loaded")
        st.caption(f"Model: {st.session_state.rag_pipeline.llm_client.model_name}")
        st.caption(f"Device: {st.session_state.rag_pipeline.llm_client.device}")

        available_models = st.session_state.rag_pipeline.llm_client.list_models()
        if available_models:
            selected_model = st.selectbox(
                "Change LLM Model (requires restart)",
                available_models,
                index=0 if config.LLM_MODEL in available_models else 0,
                disabled=True,  # Disabled for now - would require reloading
                help="To change model, set LLM_MODEL environment variable and restart",
            )
    else:
        st.error("❌ LLM Model Not Loaded")
        st.info("The model is loading. Please wait...")
        st.markdown("""
        **Model Loading:**
        - First run will download the model (may take time)
        - Model runs locally on your device
        - No API or external service required
        """)

    st.markdown("---")

    # OpenAI Settings
    st.subheader("🌐 OpenAI Settings")
    use_openai = st.checkbox("Use OpenAI GPT", value=config.USE_OPENAI)
    openai_key = st.text_input(
        "OpenAI API Key", value=config.OPENAI_API_KEY, type="password"
    )
    openai_model = st.selectbox(
        "OpenAI Model", ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"], index=0
    )

    if st.button("Apply OpenAI Settings"):
        if use_openai and not openai_key:
            st.error("Please provide an OpenAI API Key")
        else:
            st.session_state.rag_pipeline.llm_client.use_openai = use_openai
            if use_openai:
                from openai import OpenAI

                st.session_state.rag_pipeline.llm_client.openai_client = OpenAI(
                    api_key=openai_key
                )
                config.OPENAI_API_KEY = openai_key
                config.OPENAI_MODEL = openai_model
                config.USE_OPENAI = True
                st.success("✅ OpenAI Enabled")
            else:
                st.session_state.rag_pipeline.llm_client.openai_client = None
                config.USE_OPENAI = False
                st.info("ℹ️ Using Local Model")

    st.markdown("---")

    # Document upload
    st.subheader("📄 Document Upload")
    uploaded_file = st.file_uploader(
        "Upload a document",
        type=["pdf", "txt", "docx", "md"],
        help="Supported formats: PDF, TXT, DOCX, MD",
    )

    if uploaded_file is not None:
        if st.button("📥 Ingest Document"):
            with st.spinner("Processing document..."):
                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=os.path.splitext(uploaded_file.name)[1]
                ) as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_path = tmp_file.name

                # Ingest document
                result = st.session_state.rag_pipeline.ingest_document(
                    tmp_path, metadata={"filename": uploaded_file.name}
                )

                # Clean up temp file
                os.unlink(tmp_path)

                if result["success"]:
                    st.success(result["message"])
                else:
                    st.error(result["message"])

    # Text input
    st.markdown("---")
    st.subheader("📝 Text Input")
    text_input = st.text_area("Or paste text directly", height=100)
    if st.button("📥 Ingest Text"):
        if text_input.strip():
            with st.spinner("Processing text..."):
                result = st.session_state.rag_pipeline.ingest_text(text_input)
                if result["success"]:
                    st.success(result["message"])
                else:
                    st.error(result["message"])
        else:
            st.warning("Please enter some text")

    st.markdown("---")

    # Statistics
    st.subheader("📊 Statistics")
    stats = st.session_state.rag_pipeline.get_stats()
    st.metric("Documents in DB", stats["total_documents"])
    st.caption(f"LLM: {stats['model']}")
    st.caption(f"Embeddings: {stats['embedding_model']}")

    # Clear database
    st.markdown("---")
    if st.button("🗑️ Clear Database", type="secondary"):
        if st.session_state.get("confirm_clear", False):
            st.session_state.rag_pipeline.clear_database()
            st.session_state.messages = []
            st.success("Database cleared!")
            st.session_state.confirm_clear = False
        else:
            st.session_state.confirm_clear = True
            st.warning("Click again to confirm")

# Main content area
st.title("🤖 Open Source RAG Application")
st.markdown("**Retrieval-Augmented Generation using Open Source LLMs**")

# Chat interface
st.markdown("### 💬 Chat with your documents")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("📚 Sources"):
                for i, source in enumerate(message["sources"], 1):
                    st.markdown(f"**Source {i}:**")
                    st.text(
                        source["text"][:500] + "..."
                        if len(source["text"]) > 500
                        else source["text"]
                    )

# Chat input
if prompt := st.chat_input("Ask a question about your documents..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = st.session_state.rag_pipeline.query(prompt)

            st.markdown(response["answer"])

            # Show sources
            if response["sources"]:
                with st.expander(f"📚 Sources ({response['num_sources']})"):
                    for i, source in enumerate(response["sources"], 1):
                        score_info = []
                        if "rerank_score" in source:
                            score_info.append(f"Rerank: {source['rerank_score']:.4f}")
                        if "rrf_score" in source:
                            score_info.append(f"RRF: {source['rrf_score']:.4f}")

                        dist = source.get("distance")
                        if dist is not None and isinstance(dist, (int, float)):
                            score_info.append(f"Distance: {dist:.4f}")

                        score_str = f" ({', '.join(score_info)})" if score_info else ""
                        st.markdown(f"**Source {i}**{score_str}")

                        st.text(
                            source["text"][:500] + "..."
                            if len(source["text"]) > 500
                            else source["text"]
                        )
                        if source.get("metadata"):
                            st.caption(f"Metadata: {source['metadata']}")

    # Add assistant message
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response["answer"],
            "sources": response["sources"],
        }
    )

# Footer
st.markdown("---")
st.markdown(
    """
<div style='text-align: center; color: gray;'>
    <p>Built with ❤️ using Open Source LLMs | Powered by Hugging Face Transformers & ChromaDB</p>
</div>
""",
    unsafe_allow_html=True,
)
