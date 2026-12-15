"""
CLI entry point — ask questions against the documents you ingested with ingest.py.

Usage:
    python main.py
"""
from langchain_core.callbacks import BaseCallbackHandler

from graph import build_graph


class LLMCallCounter(BaseCallbackHandler):
    """Counts chat-model calls so you can see the savings."""

    def __init__(self):
        self.count = 0

    def on_chat_model_start(self, *args, **kwargs):
        self.count += 1


def main():
    app = build_graph()
    print("Financial RAG assistant. Type 'exit' to quit.\n")

    while True:
        question = input("Question: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        counter = LLMCallCounter()
        result = app.invoke(
            {
                "question": question,
                "original_question": question,
                "documents": [],
                "generation": "",
                "retries": 0,
                "answerable": False,
                "feedback": "",
            },
            config={"callbacks": [counter]},
        )

        print(f"\nAnswer:\n{result['generation']}\n")

        if result["documents"] and result["answerable"]:
            sources = sorted({
                f"{d.metadata.get('source', 'unknown')} (page {d.metadata.get('page', '?')})"
                for d in result["documents"]
            })
            print("Sources:")
            for s in sources:
                print(f"  - {s}")
        print(f"\n[LLM calls: {counter.count}]\n")


if __name__ == "__main__":
    main()
