"""
LangGraph pipeline: Corrective-RAG flow with (almost) no extra LLM calls.

    retrieve -> rerank -> (generate | rewrite_query -> retrieve)
    generate -> verify  -> (END | generate | rewrite_query -> retrieve)

LLM calls per question:
    happy path ........ 1  (generate)
    bad retrieval ..... 2  (rewrite + generate)
    insufficient ...... 3  (generate + rewrite + generate)
Hard cap is bounded by config.MAX_RETRIES.

What replaced the old LLM graders (all local, 0 LLM calls):
  - retrieval_grader (K calls)  -> cross-encoder reranker
  - hallucination_grader        -> verify node:
        1. citation validation  (every [file, page N] must match a retrieved chunk)
        2. NLI entailment       (every claim must be entailed by the chunk it cites)
  - answer_grader               -> generator returns a sentinel if it can't answer
"""
import os
import re
from typing import List, TypedDict

import numpy as np
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.graph import StateGraph, END
from rank_bm25 import BM25Okapi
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


# ---------- Hybrid search: BM25 (keywords) + Chroma (meaning), fused with RRF ----------
def _tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


_data = vectorstore.get()  # chunks already stored by ingest.py; restart the app after re-ingesting
_bm25_docs = [
    Document(page_content=t, metadata=m or {})
    for t, m in zip(_data["documents"], _data["metadatas"])
]
_bm25 = BM25Okapi([_tokenize(d.page_content) for d in _bm25_docs]) if _bm25_docs else None


def _rrf(result_lists, k: int = 60) -> List[object]:
    """Reciprocal Rank Fusion: merge several ranked lists into one."""
    scores, docs = {}, {}
    for results in result_lists:
        for rank, d in enumerate(results):
            key = (d.metadata.get("source"), d.metadata.get("page"), d.page_content)
            docs[key] = d
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
    return [docs[key] for key in sorted(scores, key=scores.get, reverse=True)]


# Local NLI model: given (premise, hypothesis) -> contradiction / entailment / neutral
nli = CrossEncoder(config.NLI_MODEL)
_id2label = getattr(nli.model.config, "id2label", {}) or {}
ENTAIL_IDX = next((int(i) for i, l in _id2label.items() if str(l).lower().startswith("entail")), 1)


# ---------- helpers ----------
def _format_context(documents) -> str:
    parts = []
    for doc in documents:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        parts.append(f"[{source}, page {page}]\n{doc.page_content}")
    return "\n\n".join(parts)


_CITATION = re.compile(r"\[([^\[\]]+?),\s*page\s*(\d+|\?)\s*\]", re.I)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"(])")


def _norm_source(source: str) -> str:
    return os.path.basename(str(source).strip().replace("\\", "/")).lower()


def _doc_key(doc):
    return (_norm_source(doc.metadata.get("source", "unknown")), str(doc.metadata.get("page", "?")))


def _citations(text: str):
    """Return [(normalized_source, page, raw_text), ...] for every [file, page N]."""
    return [(_norm_source(m.group(1)), m.group(2).strip(), m.group(0)) for m in _CITATION.finditer(text)]


def _split_claims(answer: str):
    claims = []
    for line in answer.splitlines():
        line = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s+", "", line).strip()
        if not line:
            continue
        claims.extend(s.strip() for s in _SENT_SPLIT.split(line) if s.strip())
    return claims


def _find_problems(answer: str, documents) -> List[str]:
    """Zero-LLM verification. Returns a list of human-readable problems (empty = OK)."""
    problems = []
    by_key = {}
    for d in documents:
        by_key.setdefault(_doc_key(d), []).append(d)

    # 1) Citation validation
    all_cites = _citations(answer)
    if not all_cites:
        problems.append("The answer has no citations; cite [file, page N] for every claim.")
    for raw in sorted({raw for src, page, raw in all_cites if (src, page) not in by_key}):
        problems.append(f"Citation {raw} does not match any retrieved chunk.")

    # 2) NLI entailment, one claim = one sentence
    claims = []  # (text, premises)
    for sentence in _split_claims(answer):
        text = _CITATION.sub("", sentence).strip()
        if len(text.split()) < 4 or text.endswith(":"):
            continue  # headings / fragments carry no claim
        cited = [(s, p) for s, p, _ in _citations(sentence)]
        if config.REQUIRE_SENTENCE_CITATION and not cited:
            problems.append(f'Sentence has no citation: "{text[:100]}"')
        premises = list(dict.fromkeys(d.page_content for k in cited for d in by_key.get(k, [])))
        claims.append((text, premises or [d.page_content for d in documents]))

    pairs, owner = [], []
    for i, (text, premises) in enumerate(claims):
        for premise in premises:
            pairs.append((premise, text))
            owner.append(i)

    if pairs:
        logits = np.asarray(nli.predict(pairs, show_progress_bar=False), dtype=float)
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs = probs / probs.sum(axis=1, keepdims=True)
        best = {}
        for i, p in zip(owner, probs[:, ENTAIL_IDX]):
            best[i] = max(best.get(i, 0.0), float(p))
        for i, (text, _) in enumerate(claims):
            if best.get(i, 0.0) < config.NLI_MIN_ENTAILMENT:
                problems.append(f'Not supported by the context: "{text[:100]}"')

    return problems[:6]


# ---------- nodes ----------
def retrieve(state: GraphState) -> GraphState:
    query = state["question"]
    dense = retriever.invoke(query)
    sparse = []
    if _bm25:
        scores = _bm25.get_scores(_tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: config.FETCH_K]
        sparse = [_bm25_docs[i] for i in top if scores[i] > 0]
    return {**state, "documents": _rrf([dense, sparse])}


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
    """Zero-LLM check: valid citations + every claim entailed by the retrieved text."""
    if not state["answerable"]:
        return state

    problems = _find_problems(state["generation"], state["documents"])
    if not problems:
        return {**state, "feedback": ""}

    listed = "\n".join(f"- {p}" for p in problems)
    if state["retries"] < config.MAX_RETRIES:
        return {
            **state,
            "retries": state["retries"] + 1,
            "feedback": (
                "Your previous answer had these problems:\n"
                f"{listed}\n"
                "Rewrite it using only claims that the context supports, one claim per "
                "sentence, each ending with a [file, page N] citation copied from the context headers."
            ),
        }

    # Out of retry budget: return the answer, but flag it honestly.
    warning = f"\n\n\u26a0 Could not fully verify this answer against the source documents:\n{listed}"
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
