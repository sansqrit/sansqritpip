"""The published measurements: the tool runs, its checks work, and the page contains what the notes say."""
import importlib.util
import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(os.environ.get("SANSQRIT_SOURCE_TREE") or Path(__file__).resolve().parents[1])


@pytest.fixture(scope="module")
def matrix_report():
    path = ROOT / "tools/matrix_report.py"
    if not path.is_file():
        pytest.skip("the tools folder is not here")
    spec = importlib.util.spec_from_file_location("matrix_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sections_of_the_report_give_right_results(matrix_report, tmp_path):
    r = matrix_report
    widths = r.widths()
    assert len(widths) == 36 and all(x["result"] == "correct" or x["result"].startswith("refused") for x in widths)
    assert [x["qubits"] for x in widths if x["result"].startswith("refused")] == [20, 50, 100, 200, 500]
    assert all(x["exact"] for x in r.sweeps())
    parts = r.parts(tmp_path)
    assert [x["read_per_asked"] for x in parts] == sorted(x["read_per_asked"] for x in parts)  # larger parts read more than asked
    assert all(x["used_mb"] <= x["forecast_mb"] + 0.1 for x in r.guard())
    small, large = r.implicit(1)[0], r.implicit(1)[-1]
    assert small["rule_bytes"] == large["rule_bytes"] and large["explicit_bytes"] > 50 * small["explicit_bytes"]
    assert set(r.lookup_parts(tmp_path, 1)) == {"raw", "shuffle+zlib", "bitshuffle+zlib"}
    t = r.timed(lambda: sum(range(100)), 5)
    assert 0 < t["low"] <= t["median"] <= t["high"] and t["p95"] >= t["median"]


def test_process_memory_is_measured(matrix_report):
    before = matrix_report.peak_rss()
    block = bytearray(80_000_000)
    block[::4096] = b"x" * len(block[::4096])
    assert 1 < before < 100_000 and matrix_report.peak_rss() >= before and matrix_report.peak_rss() > 80


def test_the_page_says_where_scipy_is_better():
    page = ROOT / "docs/MATRIX_STORAGE_RESULTS.md"
    if not page.is_file():
        pytest.skip("the docs folder is not here")
    text = page.read_text(encoding="utf-8")
    [slow] = re.findall(r"A full product from the file was slower than with npz in (\d) of 7 cases", text)
    [never] = re.findall(r"Binding was not faster than SciPy in (\d) of 5 cases", text)
    assert int(slow) >= 5 and int(never) >= 3  # otherwise the notes and the guide must change
    assert text.count("| never |") == int(never) and "refused:" in text and "WRONG" not in text and "| Parquet |" in text
    assert "What this does not show" in text and sys.version_info
