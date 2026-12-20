"""
LLM chains used as nodes inside the LangGraph pipeline.

Only TWO LLM chains remain (down from five):

- answer_generator: grounded answer with citations. It also signals "not enough
  info" by replying with a sentinel string, so no separate grader call is needed.
- query_rewriter:   only runs when retrieval fails or the answer was
  insufficient (rare path).

Relevance grading is done locally by a cross-encoder reranker, and answer
verification is done locally by citation validation + NLI entailment (see
graph.py). Neither costs an LLM call.
"""
from langchain_community.cache import SQLiteCache
from langchain_core.globals import set_llm_cache
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

import config

# Identical prompts (same question + same context) are served from disk, so
# repeated questions cost zero LLM calls.
set_llm_cache(SQLiteCache(database_path=".llm_cache.db"))

llm = ChatGroq(
    model=config.LLM_MODEL,
    api_key=config.GROQ_API_KEY,
    temperature=0,
    max_retries=2,
)

NOT_ENOUGH_INFO = "INSUFFICIENT_CONTEXT"


# ---------- Answer generator (1 call on the happy path) ----------
generate_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a financial analyst assistant. Answer the question using ONLY the "
     "provided context from financial documents. Write one claim per sentence, and "
     "end every sentence with its source citation copied exactly from the context "
     "headers, like [10-K_2025.pdf, page 12]. Never state a number that does not "
     "appear in the context; if you derive a figure, show the calculation using "
     "cited numbers. If the context does not contain enough "
     f"information to answer, reply with exactly {NOT_ENOUGH_INFO} and nothing else."),
    ("human", "Context:\n{context}\n\nQuestion: {question}\n\n{feedback}"),
])
answer_generator = generate_prompt | llm | StrOutputParser()


# ---------- Query rewriter (failure path only) ----------
rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the user's question to be more specific and better suited for "
     "vector retrieval over financial documents (10-Ks, earnings reports, "
     "filings). Keep it a single question, no preamble."),
    ("human", "Original question: {question}"),
])
query_rewriter = rewrite_prompt | llm | StrOutputParser()
