"""Run once (and whenever documents change):  python -m scripts.ingest"""
from app.rag.index import ingest_all

if __name__ == "__main__":
    print(f"Indexed {ingest_all()} chunks")
