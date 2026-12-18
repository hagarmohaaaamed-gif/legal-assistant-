"""Structured conversation logging with PII redaction."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import settings

_SENSITIVE_KEYS = {"email", "phone", "mobile", "password", "token", "authorization"}


def redact_payload(data: Any) -> Any:
    """Recursively strip PII fields (email, phone, etc.) before logging."""
    if isinstance(data, dict):
        return {
            k: redact_payload(v)
            for k, v in data.items()
            if str(k).lower() not in _SENSITIVE_KEYS
        }
    if isinstance(data, list):
        return [redact_payload(item) for item in data]
    return data


def log_turn(thread_id: str, payload: dict) -> None:
    if not settings.conversation_log_enabled:
        return
    log_dir = Path(settings.conversation_log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "thread_id": thread_id,
        **redact_payload(payload),
    }
    log_file = log_dir / f"{thread_id}.jsonl"
    with log_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def list_threads(user_id: str) -> list[dict]:
    """List conversation threads belonging to a user, newest first."""
    log_dir = Path(settings.conversation_log_dir)
    if not log_dir.exists():
        return []
    threads: list[dict] = []
    for path in log_dir.glob("*.jsonl"):
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            continue
        records = [json.loads(ln) for ln in lines]
        if records[0].get("user_id") != user_id:
            continue
        first_input = str(records[0].get("input") or "محادثة جديدة")
        title = first_input[:42] + ("..." if len(first_input) > 42 else "")
        threads.append({
            "thread_id": path.stem,
            "title": title,
            "updated_at": records[-1].get("ts") or "",
            "message_count": len(records),
        })
    threads.sort(key=lambda t: t["updated_at"], reverse=True)
    return threads


def get_thread_history(user_id: str, thread_id: str) -> list[dict]:
    """Return all logged turns for a user's thread."""
    safe_id = Path(thread_id).name
    log_file = Path(settings.conversation_log_dir) / f"{safe_id}.jsonl"
    if not log_file.exists():
        return []
    out: list[dict] = []
    for ln in log_file.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        if rec.get("user_id") == user_id:
            out.append(rec)
    return out


def delete_thread(user_id: str, thread_id: str) -> bool:
    """Delete a user's conversation log file if it belongs to them."""
    safe_id = Path(thread_id).name
    log_file = Path(settings.conversation_log_dir) / f"{safe_id}.jsonl"
    if not log_file.exists():
        return False
    lines = [ln for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if lines and json.loads(lines[0]).get("user_id") != user_id:
        return False
    log_file.unlink()
    return True
