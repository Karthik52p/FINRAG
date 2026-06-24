"""
CLI entry point — ask questions against the documents you ingested with ingest.py.

Usage:
    python main.py
"""
from graph import build_graph


def main():
    app = build_graph()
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


if __name__ == "__main__":
    main()
