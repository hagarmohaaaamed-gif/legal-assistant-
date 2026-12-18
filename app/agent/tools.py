"""Tools (function calling).

Two groups:
  * RETRIEVAL_TOOLS  - bound to the LLM, which decides when/how to call them (read-only, safe).
  * Action tools     - calculate_fee / create_payment_intent. They are StructuredTools too, but the
                       graph calls them deterministically. The LLM never decides to move money.
"""
from __future__ import annotations

from langchain_core.tools import tool

from app.rag.search import lawyer_details_impl, search_knowledge_impl, search_lawyers_impl
from app.services import fees, payments
from app.services.lawyers import lawyers_repo


@tool
async def search_lawyers(
    query: str,
    practice_area: str | None = None,
    jurisdiction: str | None = None,
    max_hourly_rate: float | None = None,
    language: str | None = None,
    top_k: int = 5,
) -> list[dict]:
    """ابحث عن أفضل المحامين المطابقين للمسألة. اكتب استعلاماً غنياً بالوقائع ومجال القانون والموقع."""
    return await search_lawyers_impl(query, practice_area, jurisdiction, max_hourly_rate, language, top_k)


@tool
async def search_company_knowledge(query: str, top_k: int = 6) -> list[dict]:
    """ابحث في مستندات الشركة (اللوائح والقواعد والسوابق) للإجابة اعتماداً على بيانات company_docs فقط."""
    return await search_knowledge_impl(query, top_k)


@tool
async def get_lawyer_details(lawyer_id: str, question: str = "") -> dict:
    """جلب ملف المحامي كاملاً مع مقتطفات ذات صلة بالسؤال، بالإضافة إلى معرفة الشركة إن وُجدت."""
    return await lawyer_details_impl(lawyer_id, question) or {"error": "lawyer not found"}


@tool
async def calculate_fee(lawyer_id: str, service: str = "initial_consultation", hours: float = 1.0) -> dict:
    """Calculate the exact fee breakdown (integer minor units) for a lawyer's service."""
    lawyer = lawyers_repo.get(lawyer_id)
    if not lawyer:
        return {"error": "lawyer not found"}
    return fees.calculate(lawyer, service, hours)


@tool
async def create_payment_intent(order_id: str, amount_minor: int, currency: str) -> dict:
    """Create a payment intent for an order and return the client secret for the mobile SDK."""
    return await payments.create_intent(order_id, amount_minor, currency)


RETRIEVAL_TOOLS = [search_lawyers, search_company_knowledge, get_lawyer_details]
