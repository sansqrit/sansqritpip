"""Release data of Alpha 25."""
import re
from pathlib import Path

import sansqrit as sq
from sansqrit import catalog
from sansqrit.catalog.status_a25 import CHANGES
from sansqrit.industry_a25 import list_studies

ROOT = Path(__file__).resolve().parents[1]


def test_version_and_rows():
    rows = {r["id"]: r for r in catalog.rows()}
    assert sq.__version__ == "2.0.0a25" and len(CHANGES) == 54
    assert all(rows[k]["status"] == "available" and rows[k]["apis"] == v[1] and rows[k]["note"] == v[2] for k, v in CHANGES.items())
    assert {k for k in CHANGES if k.startswith("IND-")} == {c["id"] for c in list_studies()}


def test_notes_name_the_baseline_that_is_used():
    for c in list_studies():
        word = {"MILP": "MILP", "CP-SAT": "CP-SAT", "OR-Tools": "OR-Tools routing", "min-cost": "min-cost flow", "graph optimization": "graph optimization", "graph coloring": "graph colouring", "LP": "an LP", "MINLP": "MINLP"}
        [name] = [v for k, v in word.items() if c["baseline"].startswith(k)]
        assert name in CHANGES[c["id"]][2], c


def test_new_names_load_from_the_package():
    assert sq.study.__module__ == "sansqrit.industry_a25" and sq.Workspace.__module__ == "sansqrit.governance_a25"


def test_results_table_has_every_study():
    text = (ROOT / "docs/INDUSTRY_STUDIES.md").read_text(encoding="utf-8")
    assert re.findall(r"^\| (IND-\d+) ", text, re.M) == [c["id"] for c in list_studies()]
