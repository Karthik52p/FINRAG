"""
Ingest financial documents (PDFs: 10-Ks, earnings reports, filings) into
a local Chroma vector store.

Usage:
    python ingest.py --source ./data
"""
import argparse
import os

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

import config


def load_documents(source_dir: str):
    loader = DirectoryLoader(
        source_dir,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
    )
    return loader.load()


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def build_vectorstore(chunks):
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=config.COLLECTION_NAME,
        persist_directory=config.CHROMA_DIR,
    )
    return vectorstore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="./data", help="Folder containing financial PDFs")
    args = parser.parse_args()

    if not os.path.isdir(args.source):
        raise SystemExit(f"Source folder not found: {args.source}")

    print(f"Loading PDFs from {args.source} ...")
    docs = load_documents(args.source)
    print(f"Loaded {len(docs)} pages")

    if not docs:
        raise SystemExit("No PDFs found. Drop some financial PDFs into the source folder first.")

    chunks = split_documents(docs)
    print(f"Split into {len(chunks)} chunks")

    build_vectorstore(chunks)
    print(f"Vector store persisted at {config.CHROMA_DIR}")


if __name__ == "__main__":
    main()
