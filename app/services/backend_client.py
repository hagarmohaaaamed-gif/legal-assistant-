"""Decoupled Backend API client (middleware bridge to the main platform server)."""
from __future__ import annotations

import logging
from typing import Any

import httpx

from app.config import settings
from app.services.lawyers import lawyers_repo

logger = logging.getLogger(__name__)


class BackendClient:
    """Async HTTP client for communicating with the main Backend Server APIs."""

    def __init__(self) -> None:
        self.base_url = (settings.backend_api_url or "").rstrip("/")
        self.api_key = settings.backend_api_key
        self.timeout = settings.backend_timeout_seconds

    @property
    def enabled(self) -> bool:
        return bool(settings.use_backend_api and self.base_url)

    def _headers(self, user_token: str | None = None) -> dict[str, str]:
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        if user_token:
            headers["Authorization"] = f"Bearer {user_token}"
        return headers

    async def sync_lawyers(self, endpoint: str = "/lawyers") -> int:
        """Fetch active lawyers from the main Backend API and refresh local repository."""
        if not self.enabled:
            return len(lawyers_repo.all())

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(f"{self.base_url}{endpoint}", headers=self._headers())
            resp.raise_for_status()
            payload = resp.json()
            rows = payload.get("lawyers", payload) if isinstance(payload, dict) else payload
            lawyers_repo.load_records(rows)
            logger.info("Synced %d lawyers from backend API", len(rows))
            return len(rows)

    async def notify_order_created(self, order: dict, *, user_token: str | None = None) -> dict[str, Any]:
        """Forward newly created order to the main Backend API (no-op in standalone dev)."""
        if not self.enabled:
            return {"synced": False, "mode": "standalone"}

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/orders",
                json=order,
                headers=self._headers(user_token),
            )
            resp.raise_for_status()
            return {"synced": True, "backend_response": resp.json()}


backend_client = BackendClient()
