"""Hybrid lawyer search: semantic evidence (LlamaIndex) + structured facts and hard filters (DB)."""
from __future__ import annotations

import logging

from app.config import settings
from app.rag.index import get_knowledge_index, get_lawyer_index
from app.services.lawyers import LawyerRepository, lawyers_repo


logger = logging.getLogger(__name__)


async def _retrieve(index_getter, query: str, top_k: int) -> list:
    if not settings.openai_api_key:
        return []
    try:
        idx = index_getter() if callable(index_getter) else index_getter
        return await idx.as_retriever(similarity_top_k=top_k).aretrieve(query)
    except Exception:
        logger.warning("openai retrieval failed", exc_info=True)
        return []


def matching_lawyers(
    repo: LawyerRepository,
    practice_area: str | None = None,
    jurisdiction: str | None = None,
    max_hourly_rate: float | None = None,
    language: str | None = None,
) -> list:
    """Apply structured filters. Never falls back to the full catalogue."""
    return repo.filter(practice_area, jurisdiction, max_hourly_rate, language)


async def search_knowledge_impl(query: str, top_k: int = 6) -> list[dict]:
    """Retrieve company knowledge snippets (rules, precedents, policies) from company_docs."""
    hits = await _retrieve(get_knowledge_index, query, max(top_k * 3, 12))
    out = []
    for h in hits:
        meta = h.node.metadata or {}
        if meta.get("doc_type") == "lawyer_profile":
            continue
        if meta.get("lawyer_id") and meta.get("doc_type") != "knowledge":
            continue
        out.append({
            "source": meta.get("source"),
            "doc_type": meta.get("doc_type") or "knowledge",
            "text": h.node.get_content()[:700],
            "score": round(float(h.score or 0), 3),
        })
        if len(out) >= top_k:
            break
    return out


async def search_lawyers_impl(
    query: str,
    practice_area: str | None = None,
    jurisdiction: str | None = None,
    max_hourly_rate: float | None = None,
    language: str | None = None,
    top_k: int = 5,
) -> list[dict]:
    # 1) Semantic retrieval over lawyer profiles only.
    hits = await _retrieve(get_lawyer_index, query, 30)

    evidence: dict[str, dict] = {}
    for h in hits:
        lid = h.node.metadata.get("lawyer_id")
        if not lid:
            continue  # generic knowledge chunk - not attributable to a lawyer
        e = evidence.setdefault(lid, {"scores": [], "snippets": []})
        e["scores"].append(h.score or 0.0)
        e["snippets"].append({
            "source": h.node.metadata.get("source"),
            "doc_type": h.node.metadata.get("doc_type"),
            "text": h.node.get_content()[:400],
        })

    # 2) Hard filters only. An empty pool stays empty until the user asks to widen.
    pool = matching_lawyers(
        lawyers_repo, practice_area, jurisdiction, max_hourly_rate, language,
    )
    relaxed = False

    # 3) Blend: semantic relevance dominates, quality signals break ties.
    results = []
    for l in pool:
        ev = evidence.get(l.id, {"scores": [], "snippets": []})
        top = sorted(ev["scores"], reverse=True)[:3]
        semantic = sum(top) / 3 if top else 0.0
        # Unrated lawyers (rating == 0) get a neutral 0.5 baseline instead of being penalized as 0.0
        rating_signal = (l.rating / 5) if l.rating > 0 else 0.5
        score = 0.6 * semantic + 0.25 * rating_signal
        if l.years_experience:
            score += 0.15 * min(l.years_experience / 20, 1)
        results.append({
            "lawyer_id": l.id, "name": l.name, "headline": l.headline, "photo_url": l.photo_url,
            "practice_areas": l.practice_areas, "jurisdictions": l.jurisdictions, "languages": l.languages,
            "hourly_rate": l.hourly_rate, "currency": l.currency, "rating": l.rating,
            "years_experience": l.years_experience,
            "match_score": round(score, 3), "constraints_relaxed": relaxed,
            "evidence": ev["snippets"][:3],
        })
    results.sort(key=lambda r: r["match_score"], reverse=True)
    return results[:top_k]


async def lawyer_details_impl(lawyer_id: str, question: str = "") -> dict | None:
    l = lawyers_repo.get(lawyer_id)
    if not l:
        return None
    data = l.model_dump()
    if question:
        hits = await _retrieve(get_lawyer_index, f"{l.name}: {question}", 8)
        data["relevant_documents"] = [
            {"source": h.node.metadata.get("source"), "text": h.node.get_content()[:400]}
            for h in hits if h.node.metadata.get("lawyer_id") == lawyer_id
        ][:3]
        knowledge = await search_knowledge_impl(question, top_k=3)
        if knowledge:
            data["company_knowledge"] = knowledge
    return data
