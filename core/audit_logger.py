"""Append a privacy-minimized operational audit trail."""

from collections import Counter
from pathlib import Path
from threading import Lock
from typing import Any

from core.schemas import AuditLogEntry


class AuditLogger:
    # Serialize appends even when multiple logger instances share a file.
    _lock = Lock()

    def __init__(self, log_path: Path = Path("logs/audit.jsonl")) -> None:
        self.log_path = log_path

    def log(self, entry: AuditLogEntry) -> None:
        """Append only structured fields and generate a fresh audit record ID."""
        metadata = {}
        event = entry.metadata.get("event")
        if type(event) is str and event in ("check", "send", "duplicate_blocked"):
            metadata["event"] = event
        review_passed = entry.metadata.get("review_passed")
        if type(review_passed) is bool:
            metadata["review_passed"] = review_passed

        # Build a new record so caller-supplied IDs, aliases, and arbitrary
        # metadata cannot serve as a channel for message text or credentials.
        record = AuditLogEntry(
            timestamp=entry.timestamp,
            channel=entry.channel,
            audience_scope=entry.audience_scope,
            check_status=entry.check_status,
            risk_count=entry.risk_count,
            send_status=entry.send_status,
            elapsed_ms=entry.elapsed_ms,
            is_duplicate_blocked=entry.is_duplicate_blocked,
            human_verified_match=entry.human_verified_match,
            metadata=metadata,
        )
        line = record.model_dump_json() + "\n"
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as stream:
                stream.write(line)


def summarize_audit_log(log_path: Path) -> dict[str, Any]:
    """Count recorded statuses and average entries that reported a duration."""
    checks: Counter[str] = Counter()
    sends: Counter[str] = Counter()
    total = duplicate_blocked = elapsed_total = elapsed_count = 0
    try:
        stream = log_path.open(encoding="utf-8")
    except FileNotFoundError:
        stream = None

    if stream is not None:
        with stream:
            for line in stream:
                if not line.strip():
                    continue
                entry = AuditLogEntry.model_validate_json(line)
                total += 1
                checks[entry.check_status.value] += 1
                if entry.send_status is not None:
                    sends[entry.send_status.value] += 1
                duplicate_blocked += entry.is_duplicate_blocked
                if entry.elapsed_ms is not None:
                    elapsed_count += 1
                    elapsed_total += entry.elapsed_ms

    return {
        "total": total,
        "check_status_counts": dict(checks),
        "send_status_counts": dict(sends),
        "duplicate_blocked": duplicate_blocked,
        "avg_elapsed_ms": elapsed_total / elapsed_count if elapsed_count else 0.0,
    }
