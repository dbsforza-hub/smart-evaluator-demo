import argparse, os
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings

def get_embeddings():
    if os.getenv("USE_OPENAI_EMBEDDINGS", "false").lower() in ("1","true","yes"):
        return OpenAIEmbeddings()
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def load_docs(docs_dir):
    paths = list(Path(docs_dir).glob("**/*"))
    all_docs = []
    for p in paths:
        if p.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(p))
        else:
            from langchain_community.document_loaders import TextLoader
            loader = TextLoader(str(p), encoding="utf-8")
        docs = loader.load()
        for d in docs:
            d.metadata["source_path"] = str(p)
        all_docs.extend(docs)
    return all_docs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True)
    ap.add_argument("--persist", default="./vectordb")
    args = ap.parse_args()

    docs = load_docs(args.docs)
    if not docs:
        print("No docs found.")
        return

    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    chunks = splitter.split_documents(docs)
    embeddings = get_embeddings()
    vect = Chroma.from_documents(chunks, embeddings, persist_directory=args.persist)
    vect.persist()
    print(f"Indexed {len(chunks)} chunks into {args.persist}")

if __name__ == "__main__":
    main()