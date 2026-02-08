from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Optional

SCHEMA_VERSION = "1"
EVENT_TYPES = {
    "run_start",
    "run_end",
    "span_start",
    "span_end",
    "llm_call",
    "tool_call",
    "error",
    "log",
}


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id() -> str:
    return str(uuid.uuid4())


def normalize_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def hash_payload(value: Any) -> str:
    return hashlib.sha256(normalize_json(value).encode("utf-8")).hexdigest()


def runtime_environment() -> Dict[str, str]:
    return {
        "python_ver": platform.python_version(),
        "platform": platform.platform(),
    }


@dataclass
class TraceEvent:
    schema_version: str
    run_id: str
    event_id: str
    timestamp: str
    type: str
    parent_event_id: Optional[str]
    span_id: Optional[str]
    attrs: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "event_id": self.event_id,
            "timestamp": self.timestamp,
            "type": self.type,
            "parent_event_id": self.parent_event_id,
            "span_id": self.span_id,
            "attrs": self.attrs,
        }


class TraceWriter:
    def __init__(self, path: str | Path, run_id: Optional[str] = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id or os.getenv("MNEMOS_RUN_ID") or new_id()

    def _build_event(
        self,
        event_type: str,
        attrs: Optional[Dict[str, Any]] = None,
        parent_event_id: Optional[str] = None,
        span_id: Optional[str] = None,
        event_id: Optional[str] = None,
        timestamp: Optional[str] = None,
    ) -> TraceEvent:
        if event_type not in EVENT_TYPES:
            raise ValueError(f"unsupported event type: {event_type}")
        return TraceEvent(
            schema_version=SCHEMA_VERSION,
            run_id=self.run_id,
            event_id=event_id or new_id(),
            timestamp=timestamp or iso_now(),
            type=event_type,
            parent_event_id=parent_event_id,
            span_id=span_id,
            attrs=attrs or {},
        )

    def append_event(self, event: TraceEvent | Dict[str, Any]) -> None:
        payload = event.to_dict() if isinstance(event, TraceEvent) else event
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=True))
            handle.write("\n")

    def log(
        self,
        event_type: str,
        attrs: Optional[Dict[str, Any]] = None,
        parent_event_id: Optional[str] = None,
        span_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        event = self._build_event(
            event_type=event_type,
            attrs=attrs,
            parent_event_id=parent_event_id,
            span_id=span_id,
        )
        payload = event.to_dict()
        self.append_event(payload)
        return payload


def read_events(path: str | Path) -> Iterator[Dict[str, Any]]:
    trace_path = Path(path)
    with trace_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def build_llm_attrs(
    request: Dict[str, Any],
    response_recorded: Dict[str, Any],
    start_ms: int,
    end_ms: int,
    sdk_ver: str,
) -> Dict[str, Any]:
    latency = max(end_ms - start_ms, 0)
    prompt_hash = hash_payload(request.get("messages", []))
    return {
        "request": request,
        "response_recorded": response_recorded,
        "timing": {
            "start_ms": start_ms,
            "end_ms": end_ms,
            "latency_ms": latency,
        },
        "reproducibility": {
            "request_hash": hash_payload(request),
            "prompt_hash": prompt_hash,
            "environment": runtime_environment(),
            "sdk_ver": sdk_ver,
        },
    }


def trace_path_from_env(default: str = "traces/run.jsonl") -> Path:
    return Path(os.getenv("MNEMOS_TRACE_OUT", default))


__all__ = [
    "SCHEMA_VERSION",
    "EVENT_TYPES",
    "TraceWriter",
    "build_llm_attrs",
    "hash_payload",
    "iso_now",
    "new_id",
    "read_events",
    "runtime_environment",
    "trace_path_from_env",
]
