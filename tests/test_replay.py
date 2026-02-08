from pathlib import Path

from mnemos.replay import replay_trace


def test_replay_prints_and_skips_tools_when_requested() -> None:
    fixture = Path("tests/fixtures/golden_run.jsonl")
    lines = []

    stats = replay_trace(fixture, printer=lines.append, no_tools=True)
    output = "\n".join(lines)

    assert "LLM gpt-4.1-mini" in output
    assert "TOOL lookup" in output
    assert "(skipped)" in output
    assert "Summary:" in output
    assert stats.llm_calls == 1
    assert stats.tool_calls == 1
