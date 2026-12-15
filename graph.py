"""
LangGraph pipeline: Corrective-RAG flow with (almost) no extra LLM calls.

    retrieve -> rerank -> (generate | rewrite_query -> retrieve)
    generate -> verify  -> (END | generate | rewrite_query -> retrieve)

LLM calls per question:
    happy path ........ 1  (generate)
    bad retrieval ..... 2  (rewrite + generate)
    insufficient ...... 3  (generate + rewrite + generate)
Hard cap is bounded by config.MAX_RETRIES.

What replaced the old LLM graders:
  - retrieval_grader (K calls)  -> local cross-encoder reranker (0 calls)
  - hallucination_grader        -> number-grounding check in code (0 calls)
  - answer_grader               -> generator returns a sentinel if it can't answer
"""
import re
from typing import List, TypedDict

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.graph import StateGraph, END
from sentence_transformers import CrossEncoder

import config
import chains

FALLBACK = "I don't have enough information in the indexed documents to answer this accurately."


class GraphState(TypedDict):
    question: str            # current (possibly rewritten) query used for retrieval
    original_question: str   # the user's actual question
    documents: List[object]
    generation: str
    retries: int
    answerable: bool         # False when the generator said "insufficient context"
    feedback: str            # extra instruction for a regeneration pass


embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
vectorstore = Chroma(
    collection_name=config.COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=config.CHROMA_DIR,
)
# Over-fetch candidates; the reranker narrows them down for free.
retriever = vectorstore.as_retriever(search_kwargs={"k": config.FETCH_K})
reranker = CrossEncoder(config.RERANK_MODEL)


# ---------- helpers ----------
def _format_context(documents) -> str:
    parts = []
    for doc in documents:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        parts.append(f"[{source}, page {page}]\n{doc.page_content}")
    return "\n\n".join(parts)


_CITATION = re.compile(r"\[[^\]]*\]")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> set:
    out = set()
    for m in _NUMBER.findall(text):
        n = m.replace(",", "").rstrip(".")
        if len(n.replace(".", "")) >= 2:  # ignore list markers / single digits
            out.add(n)
    return out


def _unsupported_numbers(answer: str, documents) -> set:
    answer_nums = _numbers(_CITATION.sub("", answer))  # citations contain page numbers
    context_nums = _numbers(_format_context(documents))
    return answer_nums - context_nums


# ---------- nodes ----------
def retrieve(state: GraphState) -> GraphState:
    docs = retriever.invoke(state["question"])
    return {**state, "documents": docs}


def rerank(state: GraphState) -> GraphState:
    """Local relevance filter — replaces one LLM grading call per chunk."""
    docs = state["documents"]
    if not docs:
        return state
    scores = reranker.predict([(state["original_question"], d.page_content) for d in docs])
    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    kept = [d for d, s in ranked[: config.RERANK_TOP_N] if s >= config.RERANK_MIN_SCORE]
    return {**state, "documents": kept}


def decide_after_rerank(state: GraphState) -> str:
    if state["documents"] or state["retries"] >= config.MAX_RETRIES:
        return "generate"  # with no docs, generate returns the fallback without an LLM call
    return "rewrite_query"


def rewrite_query(state: GraphState) -> GraphState:
    new_question = chains.query_rewriter.invoke({"question": state["question"]})
    return {**state, "question": new_question, "retries": state["retries"] + 1}


def generate(state: GraphState) -> GraphState:
    if not state["documents"]:
        return {**state, "generation": FALLBACK, "answerable": False, "feedback": ""}

    answer = chains.answer_generator.invoke({
        "context": _format_context(state["documents"]),
        "question": state["original_question"],
        "feedback": state["feedback"],
    }).strip()

    if chains.NOT_ENOUGH_INFO in answer:
        return {**state, "generation": FALLBACK, "answerable": False}
    return {**state, "generation": answer, "answerable": True}


def verify(state: GraphState) -> GraphState:
    """Zero-LLM grounding check: every figure in the answer must appear in the context."""
    if not state["answerable"]:
        return state

    unsupported = _unsupported_numbers(state["generation"], state["documents"])
    if not unsupported:
        return {**state, "feedback": ""}

    listed = ", ".join(sorted(unsupported))
    if state["retries"] < config.MAX_RETRIES:
        return {
            **state,
            "retries": state["retries"] + 1,
            "feedback": (
                f"Your previous answer contained figures not found in the context: {listed}. "
                "Use only figures that appear in the context. If a figure is derived, "
                "show the calculation using cited numbers."
            ),
        }

    # Out of retry budget: return the answer, but flag it honestly.
    warning = f"\n\n⚠ Could not verify these figures against the source documents: {listed}"
    return {**state, "generation": state["generation"] + warning, "feedback": ""}


def decide_after_verify(state: GraphState):
    if state["feedback"]:
        return "generate"  # regenerate with the feedback
    if not state["answerable"] and state["retries"] < config.MAX_RETRIES:
        return "rewrite_query"
    return END


def build_graph():
    graph = StateGraph(GraphState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("rerank", rerank)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("generate", generate)
    graph.add_node("verify", verify)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "rerank")
    graph.add_conditional_edges(
        "rerank",
        decide_after_rerank,
        {"generate": "generate", "rewrite_query": "rewrite_query"},
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate", "verify")
    graph.add_conditional_edges(
        "verify",
        decide_after_verify,
        {"generate": "generate", "rewrite_query": "rewrite_query", END: END},
    )

    return graph.compile()
