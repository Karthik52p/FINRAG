"""
LangGraph pipeline implementing a Corrective-RAG style flow:

    contextualize -> retrieve -> grade_documents -> (generate | rewrite_query -> retrieve)
    generate -> grade_generation -> (END | rewrite_query -> retrieve)

contextualize resolves follow-up questions ("how does that compare to last
year?") against chat_history into a standalone question before anything
else runs, which is what makes multi-turn conversation work.

The corrective loop is what makes single-turn answers reliable: a bad
retrieval gets a rewritten query and another pass instead of being fed
straight to the LLM, and an answer that isn't grounded in the retrieved
chunks (or doesn't address the question) gets sent back for another
attempt instead of being returned as-is.
"""
from typing import List, Tuple, TypedDict

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.graph import StateGraph, END

import config
import chains


class GraphState(TypedDict):
    question: str               # current (possibly rewritten) query used for retrieval
    original_question: str      # the standalone, context-resolved question shown to the final LLM call
    chat_history: List[Tuple[str, str]]   # [("human", "..."), ("ai", "..."), ...]
    documents: List[object]
    generation: str
    retries: int


embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
vectorstore = Chroma(
    collection_name=config.COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=config.CHROMA_DIR,
)
retriever = vectorstore.as_retriever(search_kwargs={"k": config.TOP_K})


def _format_chat_history(history: List[Tuple[str, str]]) -> str:
    lines = []
    for role, content in history[-6:]:  # last 3 exchanges keeps the prompt small
        prefix = "User" if role == "human" else "Assistant"
        lines.append(f"{prefix}: {content}")
    return "\n".join(lines)


def contextualize(state: GraphState) -> GraphState:
    history = state.get("chat_history") or []
    if not history:
        # first turn — nothing to resolve against, skip the extra LLM call
        return {**state, "original_question": state["question"]}

    standalone = chains.contextualize_chain.invoke({
        "chat_history": _format_chat_history(history),
        "question": state["question"],
    })
    return {**state, "question": standalone, "original_question": standalone}


def retrieve(state: GraphState) -> GraphState:
    docs = retriever.invoke(state["question"])
    return {**state, "documents": docs}


def grade_documents(state: GraphState) -> GraphState:
    relevant_docs = []
    for doc in state["documents"]:
        grade = chains.retrieval_grader.invoke({
            "question": state["original_question"],
            "document": doc.page_content,
        })
        if grade.is_relevant:
            relevant_docs.append(doc)
    return {**state, "documents": relevant_docs}


def decide_after_grading(state: GraphState) -> str:
    if state["documents"]:
        return "generate"
    if state["retries"] >= config.MAX_RETRIES:
        return "generate"  # give up gracefully — generate will say "not enough info"
    return "rewrite_query"


def rewrite_query(state: GraphState) -> GraphState:
    new_question = chains.query_rewriter.invoke({"question": state["question"]})
    return {**state, "question": new_question, "retries": state["retries"] + 1}


def _format_context(documents) -> str:
    parts = []
    for doc in documents:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        parts.append(f"[{source}, page {page}]\n{doc.page_content}")
    return "\n\n".join(parts)


def generate(state: GraphState) -> GraphState:
    if not state["documents"]:
        return {
            **state,
            "generation": "I don't have enough information in the indexed documents to answer this accurately.",
        }
    context = _format_context(state["documents"])
    answer = chains.answer_generator.invoke({
        "context": context,
        "question": state["original_question"],
    })
    return {**state, "generation": answer}


def decide_after_generation(state: GraphState) -> str:
    if not state["documents"]:
        return END  # nothing was retrieved — generate already returned the fallback message

    hallucination = chains.hallucination_grader.invoke({
        "context": _format_context(state["documents"]),
        "generation": state["generation"],
    })
    if not hallucination.is_grounded:
        return END if state["retries"] >= config.MAX_RETRIES else "rewrite_query"

    answer_check = chains.answer_grader.invoke({
        "question": state["original_question"],
        "generation": state["generation"],
    })
    if not answer_check.is_answered:
        return END if state["retries"] >= config.MAX_RETRIES else "rewrite_query"

    return END


def build_graph():
    graph = StateGraph(GraphState)
    graph.add_node("contextualize", contextualize)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade_documents", grade_documents)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("generate", generate)

    graph.set_entry_point("contextualize")
    graph.add_edge("contextualize", "retrieve")
    graph.add_edge("retrieve", "grade_documents")
    graph.add_conditional_edges(
        "grade_documents",
        decide_after_grading,
        {"generate": "generate", "rewrite_query": "rewrite_query"},
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_conditional_edges(
        "generate",
        decide_after_generation,
        {END: END, "rewrite_query": "rewrite_query"},
    )

    return graph.compile()