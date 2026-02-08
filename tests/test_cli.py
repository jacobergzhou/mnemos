import pytest

from mnemos.cli import main


def test_show_command_reports_expected_counts(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["show", "tests/fixtures/golden_run.jsonl"])
    assert exc.value.code == 0

    output = capsys.readouterr().out
    assert "LLM Calls" in output
    assert "Tool Calls" in output
    assert "1" in output
