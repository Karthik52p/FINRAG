"""
CLI entry point — ask questions against the documents you ingested with ingest.py.

Usage:
    python main.py
"""
from graph import build_graph


def main():
    app = build_graph()
    chat_history = []  # [("human", "..."), ("ai", "..."), ...] across the session
    print("Financial RAG assistant. Type 'exit' to quit.\n")

    while True:
        question = input("Question: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        result = app.invoke({
            "question": question,
            "original_question": question,
            "chat_history": chat_history,
            "documents": [],
            "generation": "",
            "retries": 0,
        })

        print(f"\nAnswer:\n{result['generation']}\n")

        if result["documents"]:
            sources = sorted({
                f"{d.metadata.get('source', 'unknown')} (page {d.metadata.get('page', '?')})"
                for d in result["documents"]
            })
            print("Sources:")
            for s in sources:
                print(f"  - {s}")
        print()

        chat_history.append(("human", question))
        chat_history.append(("ai", result["generation"]))
        chat_history = chat_history[-10:]  # keep last 5 exchanges, bound the prompt size


if __name__ == "__main__":
    main()