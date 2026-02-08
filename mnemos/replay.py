from __future__ import annotations

import difflib
import json
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .adapters import OpenAICompatibleAdapter, ProviderAdapter
from .trace import TraceWriter, build_llm_attrs, read_events


@dataclass
class ReplayStats:
    total_events: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    errors: int = 0
    duration_ms: int = 0
    tokens: int = 0


def _extract_output_text(event: Dict[str, Any]) -> str:
    attrs = event.get("attrs", {})
    response = attrs.get("response_recorded", {})
    if isinstance(response, dict):
        if response.get("text"):
            return str(response.get("text"))
        choices = response.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                msg = first.get("message")
                if isinstance(msg, dict) and msg.get("content"):
                    return str(msg.get("content"))
    return ""


def _print(printer: Callable[[str], None], line: str) -> None:
    printer(line)


def show_trace(path: str | Path, printer: Callable[[str], None] = print) -> ReplayStats:
    events = list(read_events(path))
    counter = Counter(event.get("type") for event in events)
    models = Counter()
    duration_ms = 0
    tokens = 0

    for event in events:
        attrs = event.get("attrs", {})
        if event.get("type") == "llm_call":
            model = attrs.get("request", {}).get("model")
            if model:
                models[str(model)] += 1
            usage = attrs.get("response_recorded", {}).get("usage", {})
            if isinstance(usage, dict):
                tokens += int(usage.get("total_tokens", 0) or 0)
        if event.get("type") == "run_end":
            duration_ms = max(duration_ms, int(attrs.get("duration_ms", 0) or 0))

    _print(printer, f"mnemos show: {path}")
    _print(printer, f"Events: {len(events)}")
    _print(printer, f"LLM Calls: {counter.get('llm_call', 0)}")
    _print(printer, f"Tool Calls: {counter.get('tool_call', 0)}")
    _print(printer, f"Errors: {counter.get('error', 0)}")
    _print(printer, f"Duration (ms): {duration_ms}")
    _print(printer, f"Tokens (total): {tokens}")
    if models:
        joined = ", ".join(f"{k}x{v}" for k, v in models.items())
        _print(printer, f"Models: {joined}")

    return ReplayStats(
        total_events=len(events),
        llm_calls=counter.get("llm_call", 0),
        tool_calls=counter.get("tool_call", 0),
        errors=counter.get("error", 0),
        duration_ms=duration_ms,
        tokens=tokens,
    )


def _replay_http_tool(request: Dict[str, Any]) -> Dict[str, Any]:
    method = str(request.get("method", "GET")).upper()
    url = request.get("url")
    if not url:
        raise RuntimeError("tool http request missing url")

    headers = request.get("headers") or {}
    body = request.get("body")
    data = None
    if body is not None:
        if isinstance(body, (dict, list)):
            data = json.dumps(body).encode("utf-8")
            headers = {**headers, "Content-Type": "application/json"}
        elif isinstance(body, str):
            data = body.encode("utf-8")

    req = urllib.request.Request(url=url, method=method, headers=headers, data=data)
    with urllib.request.urlopen(req, timeout=120) as resp:
        text = resp.read().decode("utf-8")
        status = resp.getcode()
    return {"status_code": status, "body": text}


def replay_trace(
    path: str | Path,
    printer: Callable[[str], None] = print,
    no_tools: bool = False,
    write_fresh: Optional[str | Path] = None,
    adapter: Optional[ProviderAdapter] = None,
    do_diff: bool = False,
) -> ReplayStats:
    events = list(read_events(path))
    adapter = adapter or OpenAICompatibleAdapter()
    fresh_writer: Optional[TraceWriter] = None

    if write_fresh:
        fresh_writer = TraceWriter(write_fresh)

    stats = ReplayStats(total_events=len(events))
    _print(printer, f"Replaying {path}")
    _print(printer, "Warning: remote model responses may be nondeterministic.")
    idx = 0

    for event in events:
        event_type = event.get("type")
        attrs = event.get("attrs", {})

        if event_type == "run_start" and fresh_writer:
            fresh_writer.log("run_start", attrs=attrs)
            continue

        if event_type == "llm_call":
            idx += 1
            stats.llm_calls += 1
            model = attrs.get("request", {}).get("model", "unknown")
            latency = attrs.get("timing", {}).get("latency_ms", "?")
            text = _extract_output_text(event)
            usage = attrs.get("response_recorded", {}).get("usage", {})
            if isinstance(usage, dict):
                stats.tokens += int(usage.get("total_tokens", 0) or 0)

            fresh_response = None
            replay_status = "recorded"

            if fresh_writer and adapter.available():
                start_ms = int(time.time() * 1000)
                try:
                    fresh_response = adapter.replay_llm_call(event)
                    end_ms = int(time.time() * 1000)
                    fresh_attrs = build_llm_attrs(
                        request=attrs.get("request", {}),
                        response_recorded=fresh_response,
                        start_ms=start_ms,
                        end_ms=end_ms,
                        sdk_ver="0.1.0",
                    )
                    fresh_writer.log("llm_call", attrs=fresh_attrs)
                    replay_status = "replayed"
                    text = fresh_response.get("text") or text
                except Exception as exc:
                    replay_status = f"SKIPPED_NETWORK ({exc})"
                    if fresh_writer:
                        fresh_writer.log("error", attrs={"message": str(exc), "source": "llm_replay"})
            elif fresh_writer and not adapter.available():
                replay_status = "SKIPPED_NETWORK"
                fresh_writer.log("llm_call", attrs=attrs)
            _print(printer, f"[{idx}] LLM {model}  {latency}ms  OK ({replay_status})")
            if text:
                _print(printer, f"    -> {text[:200]}")

        elif event_type == "tool_call":
            idx += 1
            stats.tool_calls += 1
            kind = attrs.get("kind", "tool")
            latency = attrs.get("timing", {}).get("latency_ms", "?")
            req = attrs.get("request", {})

            if kind == "http":
                label = f"{req.get('method', 'GET')} {req.get('url', '<unknown>')}"
            else:
                label = req.get("function_name", "function")

            marker = "OK"
            status = "recorded"
            fresh_tool = None

            if kind == "http" and (not no_tools) and fresh_writer:
                try:
                    start_ms = int(time.time() * 1000)
                    fresh_tool = _replay_http_tool(req)
                    end_ms = int(time.time() * 1000)
                    status = "replayed"
                    fresh_writer.log(
                        "tool_call",
                        attrs={
                            "kind": kind,
                            "request": req,
                            "response_recorded": fresh_tool,
                            "timing": {
                                "start_ms": start_ms,
                                "end_ms": end_ms,
                                "latency_ms": max(end_ms - start_ms, 0),
                            },
                        },
                    )
                except Exception as exc:
                    status = f"SKIPPED_NETWORK ({exc})"
                    marker = "SKIP"
                    fresh_writer.log("error", attrs={"message": str(exc), "source": "tool_replay"})
            else:
                if no_tools:
                    status = "skipped"
                    marker = "SKIP"
                if fresh_writer:
                    fresh_writer.log("tool_call", attrs=attrs)

            _print(printer, f"[{idx}] TOOL {label}  {latency}ms  {marker} ({status})")

        elif event_type == "error":
            stats.errors += 1
            if fresh_writer:
                fresh_writer.log("error", attrs=attrs)

        elif event_type == "run_end":
            stats.duration_ms = int(attrs.get("duration_ms", 0) or 0)
            if fresh_writer:
                fresh_writer.log("run_end", attrs=attrs)

    _print(
        printer,
        f"Summary: llm_calls={stats.llm_calls} tool_calls={stats.tool_calls} "
        f"errors={stats.errors} tokens={stats.tokens} duration_ms={stats.duration_ms}",
    )
    if write_fresh:
        _print(printer, f"Fresh trace written: {write_fresh}")

    if do_diff:
        fresh_path = write_fresh
        if not fresh_path:
            _print(printer, "Diff requested but no fresh trace path provided.")
        else:
            for line in diff_traces(path, fresh_path):
                _print(printer, line)

    return stats


def diff_traces(recorded_path: str | Path, fresh_path: str | Path) -> List[str]:
    recorded_texts = [
        _extract_output_text(event)
        for event in read_events(recorded_path)
        if event.get("type") == "llm_call"
    ]
    fresh_texts = [
        _extract_output_text(event)
        for event in read_events(fresh_path)
        if event.get("type") == "llm_call"
    ]

    recorded_joined = "\n\n".join(recorded_texts).strip() + "\n"
    fresh_joined = "\n\n".join(fresh_texts).strip() + "\n"

    return list(
        difflib.unified_diff(
            recorded_joined.splitlines(),
            fresh_joined.splitlines(),
            fromfile=str(recorded_path),
            tofile=str(fresh_path),
            lineterm="",
        )
    )
