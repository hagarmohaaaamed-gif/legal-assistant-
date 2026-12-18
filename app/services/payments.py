"""Payment gateway adapter (Stripe / External Backend API / Dev mock)."""
from __future__ import annotations

import uuid

from app.config import settings


async def create_intent(order_id: str, amount_minor: int, currency: str) -> dict:
    """Create a payment intent and return client_secret for the mobile SDK."""
    if settings.stripe_secret_key:
        import stripe

        stripe.api_key = settings.stripe_secret_key
        intent = stripe.PaymentIntent.create(
            amount=int(amount_minor),
            currency=(currency or settings.currency).lower(),
            metadata={"order_id": order_id},
        )
        return {
            "provider": "stripe",
            "payment_intent_id": intent.id,
            "client_secret": intent.client_secret,
            "amount_minor": int(amount_minor),
            "currency": currency,
        }

    # Dev / standalone mock mode
    pi_id = f"pi_mock_{uuid.uuid4().hex[:16]}"
    return {
        "provider": "mock",
        "payment_intent_id": pi_id,
        "client_secret": f"{pi_id}_secret_{uuid.uuid4().hex[:12]}",
        "amount_minor": int(amount_minor),
        "currency": currency,
    }
