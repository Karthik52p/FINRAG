"""
Streamlit chat UI for the financial RAG assistant.

Usage:
    streamlit run app.py

Make sure you've already run `python ingest.py --source ./data` at least
once, so there's something in the vector store to answer from.
"""
import streamlit as st

import config
from graph import build_graph

st.set_page_config(page_title="Financial RAG Assistant", page_icon="📊", layout="centered")
st.title("📊 Financial RAG Assistant")
st.caption("Ask questions about the financial documents you've ingested. Follow-up questions work too.")


@st.cache_resource
def get_graph():
    return build_graph()


app = get_graph()

if "messages" not in st.session_state:
    st.session_state.messages = []  # what gets rendered: [{"role", "content", "sources"}]
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # what gets fed to the graph: [(role, content), ...]

with st.sidebar:
    st.header("Settings")
    st.caption(f"Model: `{config.LLM_MODEL}`")
    st.caption(f"Collection: `{config.COLLECTION_NAME}`")
    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()

# Render everything said so far
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(f"- {s}")

question = st.chat_input("Ask about the ingested financial documents...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = app.invoke({
                "question": question,
                "original_question": question,
                "chat_history": st.session_state.chat_history,
                "documents": [],
                "generation": "",
                "retries": 0,
            })

        answer = result["generation"]
        st.markdown(answer)

        sources = []
        if result["documents"]:
            sources = sorted({
                f"{d.metadata.get('source', 'unknown')} (page {d.metadata.get('page', '?')})"
                for d in result["documents"]
            })
            with st.expander("Sources"):
                for s in sources:
                    st.markdown(f"- {s}")

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})

    st.session_state.chat_history.append(("human", question))
    st.session_state.chat_history.append(("ai", answer))
    st.session_state.chat_history = st.session_state.chat_history[-10:]
