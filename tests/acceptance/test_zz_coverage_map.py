"""Every built or partly built row, and every built gap, must be verified by at least one behavioural test."""
import ast
import importlib
import pathlib
import re

import sansqrit as sq
from sansqrit import catalog

import acc_helpers

for _m in ["test_acc_platform", "test_acc_quantum", "test_acc_data_problem", "test_acc_decision", "test_acc_legacy_and_suite",
           "test_acc_stress_fuzz"]:
    importlib.import_module(_m)


# Rows whose evidence is a data or notebook file; the named test runs that file.
FILE_ROWS = {"ME-066": "test_a6_development.py", "CG-037": "test_a6_development.py",
             "V2-146": "test_a21_coverage.py", "V2-182": "test_a21_coverage.py"}


def _names_used_in_tests():
    """Identifiers and dotted names in the development tests, read as code so comments do not count."""
    words, texts = set(), set()
    for path in (pathlib.Path(__file__).parents[1]).glob("test_*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Name): words.add(node.id)
            elif isinstance(node, ast.Attribute): words.add(node.attr)
            elif isinstance(node, ast.alias): words.add(node.name.split(".")[-1])
            elif isinstance(node, ast.Constant) and isinstance(node.value, str): texts.add(node.value)
    return words, texts


def _industry_models():
    """Functions that test_a7_development runs one by one from these tables."""
    from sansqrit.decision import industry_a7, science_a7, special_a7
    return {m[0] for t in (industry_a7, science_a7, special_a7) for m in t.MODELS}


def test_every_built_row_has_a_test():
    """Alpha 2 rows need an acceptance test tagged with their id.

    Rows built from Alpha 3 on were not tagged. For those this checks that a development test uses at least
    one of the row's APIs. That is weaker: it finds rows nothing touches, not rows tested too lightly.
    """
    words, texts = _names_used_in_tests()
    looped, registered = _industry_models(), set(sq.list_functions())
    missing = []
    for r in catalog.rows():
        if r["status"] not in {"available", "partial", "available_0_3", "partial_0_3"} or r["id"] in acc_helpers.COVERED:
            continue
        if r["id"] in FILE_ROWS:
            assert (pathlib.Path(__file__).parents[1] / FILE_ROWS[r["id"]]).is_file()
            continue
        used = False
        for api in r["apis"]:
            for name in re.split(r"[;,\s]+", api):
                name = name.rstrip("()")
                used |= (name in looped or name in texts) if name in registered else name.split(".")[-1] in words
        if not used:
            missing.append((r["id"], r["apis"]))
    assert not missing, f"{len(missing)} built rows have no test: {missing}"


def test_no_test_claims_an_unknown_row():
    ids = {r["id"] for r in catalog.rows()}
    unknown = sorted(set(acc_helpers.COVERED) - ids)
    assert not unknown, unknown
