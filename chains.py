"""
LLM-backed chains used as nodes inside the LangGraph pipeline:

- retrieval_grader:     is a retrieved chunk actually relevant to the question?
- answer_generator:     produce a grounded answer with citations
- hallucination_grader: is the answer fully supported by the retrieved context?
- answer_grader:        does the answer actually address the question asked?
- query_rewriter:       rewrite the question for a better retrieval pass

These graders are what give "accurate answers like that" — a plain
retrieve-then-generate chain has no way to notice a bad retrieval or a
made-up answer. Each grader is a small, cheap LLM call that returns a
structured true/false so the graph can decide what to do next.
"""
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

import config

llm = ChatGroq(model=config.LLM_MODEL, api_key=config.GROQ_API_KEY, temperature=0)


# ---------- Retrieval grader ----------
class GradeDocument(BaseModel):
    relevant: str = Field(description="Answer exactly 'true' or 'false' — is the document chunk relevant to the question?")

    @property
    def is_relevant(self) -> bool:
        return self.relevant.strip().lower() in ("true", "yes", "1")


grade_doc_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You grade whether a retrieved document chunk is relevant to a user's "
     "financial question. Respond true only if the chunk contains information "
     "that helps answer the question."),
    ("human", "Question: {question}\n\nDocument chunk:\n{document}"),
])
retrieval_grader = grade_doc_prompt | llm.with_structured_output(GradeDocument)


# ---------- Answer generator ----------
generate_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a financial analyst assistant. Answer the question using ONLY the "
     "provided context from financial documents. Cite the source filename and page "
     "for every figure or claim, like [10-K_2025.pdf, page 12]. If the context does "
     "not contain enough information, say so explicitly instead of guessing."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])
answer_generator = generate_prompt | llm | StrOutputParser()


# ---------- Hallucination grader ----------
class GradeHallucination(BaseModel):
    grounded: str = Field(description="Answer exactly 'true' or 'false' — is every claim in the answer supported by the context?")

    @property
    def is_grounded(self) -> bool:
        return self.grounded.strip().lower() in ("true", "yes", "1")


hallucination_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You check whether an answer is fully supported by the given context. "
     "Respond true only if every claim and figure in the answer can be traced "
     "back to the context. Numbers that don't appear in the context count as unsupported."),
    ("human", "Context:\n{context}\n\nAnswer:\n{generation}"),
])
hallucination_grader = hallucination_prompt | llm.with_structured_output(GradeHallucination)


# ---------- Answer relevance grader ----------
class GradeAnswer(BaseModel):
    addresses_question: str = Field(description="Answer exactly 'true' or 'false' — does the answer actually address the question?")

    @property
    def is_answered(self) -> bool:
        return self.addresses_question.strip().lower() in ("true", "yes", "1")


answer_grade_prompt = ChatPromptTemplate.from_messages([
    ("system", "Check whether the answer actually addresses the user's question, "
               "rather than being generic, off-topic, or evasive."),
    ("human", "Question: {question}\n\nAnswer:\n{generation}"),
])
answer_grader = answer_grade_prompt | llm.with_structured_output(GradeAnswer)


# ---------- Query rewriter ----------
rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the user's question to be more specific and better suited for "
     "vector retrieval over financial documents (10-Ks, earnings reports, "
     "filings). Keep it a single question, no preamble."),
    ("human", "Original question: {question}"),
])
query_rewriter = rewrite_prompt | llm | StrOutputParser()


# ---------- Contextualizer (multi-turn follow-ups) ----------
contextualize_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Given a chat history and the latest user question, which might reference "
     "something earlier in the conversation (e.g. 'that', 'it', 'compared to "
     "last year'), rewrite the latest question into a standalone question that "
     "can be understood with no chat history at all. If it's already "
     "standalone, return it unchanged. Output ONLY the question, no preamble, "
     "no quotes."),
    ("human", "Chat history:\n{chat_history}\n\nLatest question: {question}"),
])
contextualize_chain = contextualize_prompt | llm | StrOutputParser()