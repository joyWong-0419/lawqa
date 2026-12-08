"""Persist and reload QA runs (JSON Lines, one record per question)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .context_builder import BuiltContext
from .generator import GeneratedAnswer
from .verifier import VerificationReport


DEFAULT_HISTORY_REL_PATH = Path("logs") / "qa_history.jsonl"


def append_qa_history(
    history_path: Path,
    *,
    query: str,
    context: BuiltContext,
    answer: GeneratedAnswer,
    report: VerificationReport,
) -> Path:
    history_path = Path(history_path)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "query": query,
        "is_out_of_scope": answer.is_out_of_scope,
        "passed": report.passed,
        "model_name": answer.model_name,
        "latency_ms": answer.latency_ms,
        "tool_calls_trace": answer.tool_calls_trace,
        "verify_retry_count": answer.verify_retry_count,
        "context": context.to_dict(),
        "answer": answer.to_dict(),
        "report": report.to_dict(),
    }
    with history_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return history_path


def load_recent_history(history_path: Path, limit: int = 5) -> list[dict[str, Any]]:
    history_path = Path(history_path)
    if not history_path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in history_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records[-limit:] if limit > 0 else records
