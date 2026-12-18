"""Pydantic models shared by the agent, the services and the API layer."""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


# ----------------------------------------------------------------- lawyers
class Lawyer(BaseModel):
    id: str
    name: str
    headline: str
    bio: str
    practice_areas: list[str]
    jurisdictions: list[str]
    languages: list[str]
    hourly_rate: float
    consultation_fee_minor: int | None = None
    currency: str = "usd"
    rating: float = 0.0
    years_experience: int = 0
    accepting_clients: bool = True
    photo_url: str | None = None


# -------------------------------------------------- structured LLM outputs
class CaseFile(BaseModel):
    """Everything the agent has learned about the client's matter so far."""
    summary: str = ""
    practice_area: str | None = None       # must be one of the platform taxonomy values
    jurisdiction: str | None = None
    urgency: Literal["low", "medium", "high", "emergency"] | None = None
    parties: list[str] = Field(default_factory=list)
    key_facts: list[str] = Field(default_factory=list)
    desired_outcome: str | None = None
    budget_max_hourly: float | None = None
    preferred_language: str | None = None
    missing_info: list[str] = Field(default_factory=list)


class IntakeAnalysis(BaseModel):
    case: CaseFile
    reply_mode: Literal["collect", "discuss"] = Field(
        "collect",
        description=(
            "collect: العميل يجيب أو يُوجَّه لملء معلومة ناقصة. "
            "discuss: العميل يسأل أو يناقش — أجب أولاً ثم وجّه بلطف إن لزم."
        ),
    )
    is_complete: bool = Field(description="True only if enough is known to match a lawyer.")
    next_question: str | None = Field(
        None,
        description="الرد الكامل بالعربية للعميل: إجابة و/أو سؤال توضيحي واحد قصير.",
    )
    quick_replies: list[str] = Field(default_factory=list, description="حتى 4 اقتراحات قصيرة بالعربية للضغط والإجابة.")


class RankedLawyer(BaseModel):
    lawyer_id: str
    reason: str = Field(description="جملة أو جملتان بالعربية تربط هذا المحامي بهذه القضية تحديداً.")


class Recommendation(BaseModel):
    message: str = Field(description="رسالة قصيرة وودية بالعربية تقدّم القائمة المختصرة.")
    ranked: list[RankedLawyer]


class SelectionIntent(BaseModel):
    intent: Literal["select", "ask_question", "refine_case", "unclear"]
    lawyer_id: str | None = None


# ------------------------------------------------------------- UI contract
class UIAction(str, Enum):
    SHOW_CHAT = "SHOW_CHAT"
    SHOW_LAWYER_CARDS = "SHOW_LAWYER_CARDS"
    SHOW_CHECKOUT = "SHOW_CHECKOUT"
    SHOW_CONFIRMATION = "SHOW_CONFIRMATION"
    SHOW_ERROR = "SHOW_ERROR"


class UIDirective(BaseModel):
    """Tells the Flutter app which surface to render. Always present in every response."""
    action: UIAction = UIAction.SHOW_CHAT
    payload: dict = Field(default_factory=dict)
    suggested_replies: list[str] = Field(default_factory=list)
    input_enabled: bool = True


# -------------------------------------------------------------------- orders
class OrderStatus(str, Enum):
    PENDING = "pending"
    PAID = "paid"
    FAILED = "failed"
    CANCELLED = "cancelled"


class Order(BaseModel):
    """Checkpoint-shaped order. Status moves only from pending, and only via the methods below."""
    order_id: str
    user_id: str
    status: OrderStatus = OrderStatus.PENDING
    lawyer: dict
    case_summary: str
    fee: dict
    payment_intent_id: str | None = None
    created_at: str

    def to_state(self) -> dict:
        """Plain JSON for the checkpointer and the Flutter checkout payload."""
        return self.model_dump(mode="json")

    def cancel(self) -> None:
        if self.status == OrderStatus.PENDING:
            self.status = OrderStatus.CANCELLED

    def mark_paid(self) -> None:
        if self.status == OrderStatus.PENDING:
            self.status = OrderStatus.PAID

    def mark_failed(self) -> None:
        if self.status == OrderStatus.PENDING:
            self.status = OrderStatus.FAILED
