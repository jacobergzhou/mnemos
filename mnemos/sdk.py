from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional

from .trace import TraceWriter, build_llm_attrs, trace_path_from_env

SDK_VERSION = "0.1.0"
_current_writer: Optional[TraceWriter] = None


def init(path: Optional[str | Path] = None, run_id: Optional[str] = None) -> TraceWriter:
    global _current_writer
    target = Path(path) if path else trace_path_from_env()
    _current_writer = TraceWriter(target, run_id=run_id)
    return _current_writer


def get_writer() -> TraceWriter:
    global _current_writer
    if _current_writer is None:
        _current_writer = init()
    return _current_writer


def log_event(
    event_type: str,
    attrs: Optional[Dict[str, Any]] = None,
    parent_event_id: Optional[str] = None,
    span_id: Optional[str] = None,
) -> Dict[str, Any]:
    return get_writer().log(
        event_type=event_type,
        attrs=attrs,
        parent_event_id=parent_event_id,
        span_id=span_id,
    )


@contextmanager
def start_run(name: str = "run", attrs: Optional[Dict[str, Any]] = None) -> Iterator[TraceWriter]:
    writer = get_writer()
    started = int(time.time() * 1000)
    start_event = writer.log("run_start", attrs={"name": name, **(attrs or {}), "start_ms": started})
    try:
        yield writer
    except Exception as exc:
        writer.log(
            "error",
            attrs={
                "message": str(exc),
                "exception_type": exc.__class__.__name__,
            },
            parent_event_id=start_event["event_id"],
        )
        raise
    finally:
        ended = int(time.time() * 1000)
        writer.log(
            "run_end",
            attrs={
                "name": name,
                "end_ms": ended,
                "duration_ms": max(ended - started, 0),
            },
            parent_event_id=start_event["event_id"],
        )


def record_llm_call(
    request: Dict[str, Any],
    caller: Callable[..., Any],
    parent_event_id: Optional[str] = None,
    **kwargs: Any,
) -> Any:
    start_ms = int(time.time() * 1000)
    response = caller(**kwargs)
    end_ms = int(time.time() * 1000)

    response_recorded: Dict[str, Any]
    if isinstance(response, dict):
        response_recorded = response
    else:
        text = getattr(response, "output_text", None) or getattr(response, "text", None)
        response_recorded = {
            "text": text,
            "raw": repr(response),
        }

    attrs = build_llm_attrs(
        request=request,
        response_recorded=response_recorded,
        start_ms=start_ms,
        end_ms=end_ms,
        sdk_ver=SDK_VERSION,
    )
    log_event("llm_call", attrs=attrs, parent_event_id=parent_event_id)
    return response


def record_tool_call(
    kind: str,
    request: Dict[str, Any],
    response_recorded: Dict[str, Any],
    start_ms: int,
    end_ms: int,
    parent_event_id: Optional[str] = None,
) -> Dict[str, Any]:
    return log_event(
        "tool_call",
        attrs={
            "kind": kind,
            "request": request,
            "response_recorded": response_recorded,
            "timing": {
                "start_ms": start_ms,
                "end_ms": end_ms,
                "latency_ms": max(end_ms - start_ms, 0),
            },
        },
        parent_event_id=parent_event_id,
    )
