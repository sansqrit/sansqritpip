"""The published learning results: the tool gives right results, and the page says what the notes say."""
import importlib.util
import os
import re
from pathlib import Path

import pytest

ROOT = Path(os.environ.get("SANSQRIT_SOURCE_TREE") or Path(__file__).resolve().parents[1])


@pytest.fixture(scope="module")
def report():
    path = ROOT / "tools/learning_report.py"
    if not path.is_file():
        pytest.skip("the tools folder is not here")
    spec = importlib.util.spec_from_file_location("learning_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.QUICK = True
    return module


def test_sections(report):
    for r in report.agreement()["rows"]:
        assert float(r[3]) < 1e-12 and float(r[4]) < 1e-7 and float(r[5]) < 1e-7
    reuse = {r[0]: r[1] for r in report.controls()["rows"]}
    assert reuse["the same structure 40 times"] == "39" and reuse["40 random structures (negative control)"] == "0"
    for r in report.sweeps()["rows"]:
        assert float(r[9]) < 1e-12 and float(r[10]) < 1e-7
    assert all(float(r[-1]) < 1e-11 for r in report.compiled()["rows"])


def test_both_sides_get_the_same_number_of_tries(report):
    for task in ("classification", "regression"):
        circuits, classical = report.methods(3, task)
        assert len(circuits) == len(classical) == 7 and {len(v) for v in (*circuits.values(), *classical.values())} == {2} and not set(circuits) & set(classical)


def test_the_choice_ignores_test_rows(report):
    r = report.compared("rings", lambda: report.st.dataset("rings", 60, noise=0.2), "classification")
    name, first, a, other, b, metric, spread = r["winner"]
    table = {q[0]: float(q[1]) for q in r["rows"]}
    assert metric == "auc" and table[first] == pytest.approx(a, abs=1e-2) and table[other] == pytest.approx(b, abs=1e-2) and "validation rows" in r["text"]


def test_the_page_reports_losses_too():
    page = ROOT / "docs/LEARNING_RESULTS.md"
    if not page.is_file():
        pytest.skip("the docs folder is not here")
    text = page.read_text(encoding="utf-8")
    assert "nothing here is evidence of a quantum advantage" in text and "real data" in text and " nan " not in text
    [rows] = re.findall(r"\| data \|.*?\n\n", text, flags=re.S)
    assert rows.count("\n| ") == 6 and "small sizes" not in text
    [circuit, classical] = re.findall(r"in favour of a circuit on (.*?), and in favour of a classical method on (.*?)\. The rest", text)[0]
    assert circuit and classical
    for row in ("GL-041", "GL-042", "GL-046", "GL-055", "GL-056", "GL-057", "GL-059", "GL-060", "GL-061", "GL-062", "MR-020", "QML-014", "QML-015", "QML-016", "QML-017", "QML-024", "QML-026", "QML-033", "QML-037", "QML-038", "QML-039", "QML-040", "QML-042", "QML-043", "QML-044", "QML-045"):
        assert row in text
