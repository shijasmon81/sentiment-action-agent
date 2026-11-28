"""Sandboxed executor: every executed action is appended to an outbox and an audit log.

In production these functions would call a ticketing system, Slack, email and a
payments API. Here they write JSON lines, so the whole flow can be inspected safely.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .policy import Decision, Review


class Executor:
    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.outbox = self.out_dir / "outbox.jsonl"
        self.audit = self.out_dir / "audit_log.jsonl"

    def _append(self, path: Path, record: dict) -> None:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def handle(self, feedback_id: str, review: Review, approved_by: str | None) -> dict:
        """Execute if allowed, and always record the decision in the audit log."""
        a = review.action
        executed = review.decision is Decision.auto or (
            review.decision is Decision.needs_approval and approved_by is not None
        )
        record = {
            "id": str(uuid.uuid4())[:8],
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "feedback_id": feedback_id,
            "action": a.type.value,
            "team": a.team,
            "summary": a.summary,
            "decision": review.decision.value,
            "reasons": review.reasons,
            "approved_by": approved_by,
            "executed": executed,
        }
        if executed:
            payload = {k: v for k, v in {
                "reply_text": a.reply_text,
                "refund_amount": a.refund_amount,
            }.items() if v is not None}
            self._append(self.outbox, {**record, **payload})
        self._append(self.audit, record)
        return record
