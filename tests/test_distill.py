import pytest

from distill import clean, distill


def row(text, output="a useful and complete answer"):
    return {"instruction": text, "output": output}


def test_clean_removes_duplicates_and_empty():
    rows = [row("alpha"), row("ALPHA"), row("beta", "")]
    assert clean(rows) == [rows[0]]


def test_compression_target():
    rows = [row(f"question about topic{i}") for i in range(10)]
    result, stats = distill(rows, 0.4)
    assert len(result) == 6
    assert stats["compression"] == 0.4


def test_bad_input():
    with pytest.raises(ValueError):
        distill([], 0.4)
    with pytest.raises(ValueError):
        distill([row("x")], 1.0)
