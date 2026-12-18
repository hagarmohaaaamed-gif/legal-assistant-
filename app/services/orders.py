"""Persistent Order repository backed by SQLite (swappable for Postgres in production)."""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from app.config import settings
from app.domain.models import Order, OrderStatus


def _default_orders_db() -> str:
    base = Path(settings.checkpoint_db).parent
    base.mkdir(parents=True, exist_ok=True)
    return str(base / "orders.sqlite")


class OrderRepository:
    """Manages orders with idempotent creation, strict state transitions, and SQLite persistence."""

    def __init__(self, db_path: str | None = None):
        self._db_path = db_path or _default_orders_db()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY,
                idempotency_key TEXT UNIQUE NOT NULL,
                user_id TEXT NOT NULL,
                status TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def _save(self, key: str, order: Order) -> dict:
        state = order.to_state()
        self._conn.execute(
            """
            INSERT INTO orders (order_id, idempotency_key, user_id, status, payload_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(order_id) DO UPDATE SET
                status = excluded.status,
                payload_json = excluded.payload_json
            """,
            (
                order.order_id,
                key,
                order.user_id,
                order.status.value,
                json.dumps(state, ensure_ascii=False),
                order.created_at,
            ),
        )
        self._conn.commit()
        return state

    def _load(self, order_id: str) -> tuple[str, Order] | None:
        row = self._conn.execute(
            "SELECT idempotency_key, payload_json FROM orders WHERE order_id = ?",
            (order_id,),
        ).fetchone()
        if not row:
            return None
        return row[0], Order(**json.loads(row[1]))

    def create_pending(
        self,
        *,
        key: str,
        user_id: str,
        lawyer: dict,
        case_summary: str,
        fee: dict,
        payment_intent_id: str | None = None,
    ) -> dict:
        existing = self._conn.execute(
            "SELECT payload_json FROM orders WHERE idempotency_key = ?",
            (key,),
        ).fetchone()
        if existing:
            return json.loads(existing[0])

        order_id = f"ord_{uuid.uuid4().hex[:12]}"
        order = Order(
            order_id=order_id,
            user_id=user_id,
            status=OrderStatus.PENDING,
            lawyer=lawyer,
            case_summary=case_summary,
            fee=fee,
            payment_intent_id=payment_intent_id,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        return self._save(key, order)

    def get(self, order_id: str) -> dict | None:
        loaded = self._load(order_id)
        return loaded[1].to_state() if loaded else None

    def set_payment_intent(self, order_id: str, payment_intent_id: str) -> dict | None:
        loaded = self._load(order_id)
        if not loaded:
            return None
        key, order = loaded
        order.payment_intent_id = payment_intent_id
        return self._save(key, order)

    def mark_paid(self, order_id: str) -> dict | None:
        loaded = self._load(order_id)
        if not loaded:
            return None
        key, order = loaded
        order.mark_paid()
        return self._save(key, order)

    def cancel(self, order_id: str) -> dict | None:
        loaded = self._load(order_id)
        if not loaded:
            return None
        key, order = loaded
        order.cancel()
        return self._save(key, order)

    def mark_failed(self, order_id: str) -> dict | None:
        loaded = self._load(order_id)
        if not loaded:
            return None
        key, order = loaded
        order.mark_failed()
        return self._save(key, order)


orders_repo = OrderRepository()
