# mnemos

`mnemos` is a small open-source CLI + SDK for AI replayability.

Workflow: `record -> run app -> replay -> diff`.

## Install

```bash
pip install -e .
```

## Getting Started

```bash
mnemos init
mnemos record --out traces/run.jsonl -- python examples/demo_agent.py
mnemos show traces/run.jsonl
mnemos replay traces/run.jsonl
mnemos replay traces/run.jsonl --write-fresh traces/fresh.jsonl --diff
mnemos diff traces/run.jsonl --fresh traces/fresh.jsonl
```

The first replay works without API keys by using recorded outputs.

## SDK usage

```python
import mnemos

mnemos.init()  # reads MNEMOS_TRACE_OUT if set
with mnemos.start_run(name="my_run"):
    mnemos.log_event("log", attrs={"message": "hello"})
```

Record an OpenAI-style call through a simple wrapper:

```python
response = mnemos.record_llm_call(
    request={
        "provider": "openai",
        "model": "gpt-4.1-mini",
        "endpoint": "chat.completions",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.2,
        "top_p": 1,
        "max_tokens": 200,
        "other_params": {},
    },
    caller=fake_llm_fn,
    messages=[{"role": "user", "content": "hi"],
    model="gpt-4.1-mini",
)
```

## CLI

- `mnemos init` creates `.mnemos/config.toml`.
- `mnemos record --out traces/run.jsonl -- <cmd>` runs a subprocess and exports `MNEMOS_TRACE_OUT`.
- `mnemos show traces/run.jsonl` prints run counts and summary stats.
- `mnemos replay traces/run.jsonl [--no-tools] [--write-fresh ...] [--diff]` replays events in order.
- `mnemos diff traces/run.jsonl --fresh traces/fresh.jsonl` shows unified diff on normalized LLM output text.

## Trace schema (JSONL)

Each line is one event with stable fields:

- `schema_version`
- `run_id`
- `event_id`
- `timestamp`
- `type` in `run_start|run_end|span_start|span_end|llm_call|tool_call|error|log`
- `parent_event_id`
- `span_id`
- `attrs`

See `tests/fixtures/golden_run.jsonl` for a concrete example.
