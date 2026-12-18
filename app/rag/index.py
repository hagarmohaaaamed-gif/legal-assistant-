"""LlamaIndex setup: vector index over company_docs (knowledge + lawyer profiles).

Every chunk carries metadata (doc_type, lawyer_id, source) so retrieval can be grouped per lawyer.
The index is used for *retrieval only*; generation is handled by LangGraph nodes.
"""
from __future__ import annotations

import time
from pathlib import Path

import chromadb
from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.ingestion import DocstoreStrategy, IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from app.config import settings
from app.rag.arabic_text import contains_evidence_marker, fix_arabic_pdf_text
from app.services.lawyers import lawyers_repo

_lawyer_index: VectorStoreIndex | None = None
_knowledge_index: VectorStoreIndex | None = None

COMPANY_DOCS_DIR = Path(settings.data_dir) / "company_docs"
LAWYER_COLLECTION = "lawyer_profiles_openai"
KNOWLEDGE_COLLECTION = "company_knowledge_openai"
LEGACY_COLLECTION = "company_docs_gemini"
EXCLUDED_KNOWLEDGE = {
    "legal_precedents.txt",
    "legal_rules.txt",
    "law_of_evidence.txt",
}
TEXT_EXTS = {".txt", ".md"}
PDF_EXTS = {".pdf"}
DOC_EXTS = {".docx"}


def _configure() -> None:
    Settings.embed_model = OpenAIEmbedding(
        model=settings.embed_model,
        api_key=settings.openai_api_key,
        embed_batch_size=64,
    )
    Settings.llm = None  # retrieval only; chat goes through LangGraph + OpenAI


def _chroma():
    return chromadb.PersistentClient(path=settings.chroma_path)


def _vector_store(name: str) -> ChromaVectorStore:
    return ChromaVectorStore(chroma_collection=_chroma().get_or_create_collection(name))


def _cache_path(collection: str) -> Path:
    base = Path(settings.ingestion_cache_path)
    return base.with_name(f"{base.stem}_{collection}{base.suffix}")


def get_lawyer_index() -> VectorStoreIndex:
    global _lawyer_index
    if _lawyer_index is None:
        _configure()
        _lawyer_index = VectorStoreIndex.from_vector_store(_vector_store(LAWYER_COLLECTION))
    return _lawyer_index


def get_knowledge_index() -> VectorStoreIndex:
    global _knowledge_index
    if _knowledge_index is None:
        _configure()
        _knowledge_index = VectorStoreIndex.from_vector_store(_vector_store(KNOWLEDGE_COLLECTION))
    return _knowledge_index


def get_index() -> VectorStoreIndex:
    """Backward-compatible alias for the knowledge index."""
    return get_knowledge_index()


def reset_index_cache() -> None:
    global _lawyer_index, _knowledge_index
    _lawyer_index = None
    _knowledge_index = None


# ---------------------------------------------------------------- ingestion
def _file_metadata(path: Path) -> dict:
    return {"source": path.name, "doc_type": "knowledge", "corpus": "company_docs"}


def _is_excluded(path: Path) -> bool:
    return path.name.lower() in EXCLUDED_KNOWLEDGE


def _is_evidence_pdf(path: Path) -> bool:
    stem = path.stem.lower().replace(" ", "").replace("_", "").replace("-", "")
    return "evidence" in stem or "اثبات" in stem


def _extract_pdf(path: Path) -> str:
    import pymupdf

    doc = pymupdf.open(path)
    parts = []
    for i, page in enumerate(doc, 1):
        fixed = fix_arabic_pdf_text(page.get_text("text") or "").strip()
        if fixed:
            parts.append(f"--- صفحة {i} ---\n{fixed}")
    return "\n\n".join(parts)


def _lawyer_profile_documents() -> list[Document]:
    docs = []
    for l in lawyers_repo.all():
        if not l.accepting_clients:
            continue
        text = (
            f"{l.name} — {l.headline}\n{l.bio}\n"
            f"مجالات الممارسة: {', '.join(l.practice_areas)}. "
            f"الاختصاص المكاني: {', '.join(l.jurisdictions)}. "
            f"اللغات: {', '.join(l.languages)}. التقييم: {l.rating}."
        )
        docs.append(Document(
            text=text, doc_id=f"lawyer_profile::{l.id}",
            metadata={"doc_type": "lawyer_profile", "lawyer_id": l.id, "source": "profile", "corpus": "company_docs"},
        ))
    return docs


def _load_company_documents() -> list[Document]:
    """Load knowledge files from company_docs. PDFs are extracted with Arabic fixes."""
    if not COMPANY_DOCS_DIR.is_dir():
        raise FileNotFoundError(f"Missing company docs directory: {COMPANY_DOCS_DIR}")

    docs: list[Document] = []
    seen_stems: set[str] = set()

    # Prefer cleaned .txt companions over raw PDFs with the same stem.
    for path in sorted(COMPANY_DOCS_DIR.rglob("*")):
        if not path.is_file() or path.name.startswith(".") or _is_excluded(path):
            continue
        suffix = path.suffix.lower()
        if suffix not in TEXT_EXTS | PDF_EXTS | DOC_EXTS:
            continue

        stem_key = path.stem.lower().replace(" ", "_").replace("-", "_")
        if suffix in PDF_EXTS and _usable_txt_companion(path, stem_key):
            continue

        if stem_key in seen_stems and suffix in PDF_EXTS:
            continue

        if suffix in TEXT_EXTS:
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
        elif suffix in PDF_EXTS:
            text = _extract_pdf(path).strip()
            if _is_evidence_pdf(path) and not contains_evidence_marker(text):
                print(f"Skipping {path.name}: extracted text failed the evidence-law quality check")
                continue
        else:
            try:
                import docx2txt
                text = (docx2txt.process(str(path)) or "").strip()
            except Exception:
                continue

        if not text:
            continue
        seen_stems.add(stem_key)
        docs.append(Document(
            text=text,
            doc_id=f"company_doc::{path.name}",
            metadata=_file_metadata(path),
        ))
    return docs


def _usable_txt_companion(pdf: Path, stem_key: str) -> bool:
    """Skip a PDF only when a non-excluded text twin exists."""
    loose = pdf.stem.lower().replace(" ", "").replace("_", "").replace("-", "")
    for path in COMPANY_DOCS_DIR.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in TEXT_EXTS or _is_excluded(path):
            continue
        key = path.stem.lower().replace(" ", "_").replace("-", "_")
        folded = path.stem.lower().replace(" ", "").replace("_", "").replace("-", "")
        if key == stem_key or folded == loose:
            return True
    return False


def _build_pipeline(collection: str) -> IngestionPipeline:
    _configure()
    cache = _cache_path(collection)
    cache.parent.mkdir(parents=True, exist_ok=True)
    docstore = SimpleDocumentStore.from_persist_path(str(cache)) if cache.exists() else SimpleDocumentStore()
    return IngestionPipeline(
        transformations=[SentenceSplitter(chunk_size=512, chunk_overlap=64), Settings.embed_model],
        vector_store=_vector_store(collection),
        docstore=docstore,
        docstore_strategy=DocstoreStrategy.UPSERTS,
    )


def _drop_legacy_collection() -> None:
    client = _chroma()
    names = [c.name for c in client.list_collections()]
    if LEGACY_COLLECTION in names:
        client.delete_collection(LEGACY_COLLECTION)


def _reset_collection(name: str) -> None:
    client = _chroma()
    names = [c.name for c in client.list_collections()]
    if name in names:
        client.delete_collection(name)


def _run_pipeline(collection: str, docs: list[Document], max_retries: int) -> int:
    if not docs:
        return 0
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        _reset_collection(collection)
        pipeline = _build_pipeline(collection)
        try:
            nodes = pipeline.run(documents=docs)
            pipeline.docstore.persist(str(_cache_path(collection)))
            return len(nodes)
        except Exception as exc:
            last_err = exc
            msg = str(exc).lower()
            if "perday" in msg or "per_day" in msg:
                raise RuntimeError(
                    "Daily Gemini embedding quota is exhausted. "
                    "Re-run `python -m scripts.ingest` after it resets."
                ) from exc
            if "resource_exhausted" in msg or "429" in msg:
                wait = 70
                print(f"Embedding quota hit (attempt {attempt}/{max_retries}); waiting {wait}s…", flush=True)
                time.sleep(wait)
                continue
            raise
    assert last_err is not None
    raise last_err


def ingest_all(max_retries: int = 6) -> int:
    """Index lawyer profiles and knowledge into separate collections. Safe to re-run."""
    lawyers = _lawyer_profile_documents()
    knowledge = _load_company_documents()
    total = _run_pipeline(LAWYER_COLLECTION, lawyers, max_retries)
    total += _run_pipeline(KNOWLEDGE_COLLECTION, knowledge, max_retries)
    _drop_legacy_collection()
    reset_index_cache()
    return total
