from pathlib import Path

from mnemos.trace import SCHEMA_VERSION, TraceWriter, hash_payload, read_events


def test_trace_writer_and_reader_roundtrip(tmp_path: Path) -> None:
    out = tmp_path / "run.jsonl"
    writer = TraceWriter(out, run_id="run-123")
    writer.log("run_start", attrs={"name": "test"})
    writer.log("run_end", attrs={"name": "test"})

    events = list(read_events(out))
    assert len(events) == 2
    assert events[0]["schema_version"] == SCHEMA_VERSION
    assert events[0]["run_id"] == "run-123"
    assert events[0]["type"] == "run_start"
    assert events[1]["type"] == "run_end"


def test_hash_payload_is_stable_for_key_order() -> None:
    a = {"x": 1, "y": {"b": 2, "a": 3}}
    b = {"y": {"a": 3, "b": 2}, "x": 1}
    assert hash_payload(a) == hash_payload(b)
