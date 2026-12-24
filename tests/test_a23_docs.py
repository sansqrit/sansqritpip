"""The documentation is executed, not read: every snippet, command, local link and version statement."""
import importlib.util
import os
import sys
from pathlib import Path

import pytest

import sansqrit

ROOT = Path(os.environ.get("SANSQRIT_SOURCE_TREE") or Path(__file__).resolve().parents[1])
if not (ROOT / "tools/check_docs.py").exists():
    pytest.skip("needs the source tree", allow_module_level=True)


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


check_docs = load("check_docs")
EXAMPLES = check_docs.examples()


def own(path, python=None):
    """Snippets of a document that are not copies of a packaged example file; optionally only the Python ones, or only the others."""
    return [n for n, language, source in check_docs.snippets(path) if not (language == "sansqrit" and check_docs.normal(source) in EXAMPLES)
            and python in (None, language == "python")]


DOCUMENTS = [p for p in check_docs.documents() if own(p)]
DISTRIBUTED = [p for p in DOCUMENTS if "sansqrit worker" in p.read_text(encoding="utf-8") and any("8765" in s and lang == "python" for _, lang, s in check_docs.snippets(p))]


def verdict(rows):
    assert rows
    bad = [f"{r['file']}:{r['line']} {r['problem']}" for r in rows if r["problem"] and not r["missing"]]
    assert not bad, "\n".join(bad)


@pytest.mark.parametrize("path", DOCUMENTS, ids=lambda p: p.name)
def test_every_snippet_runs(path):
    chosen = own(path, python=False) if path in DISTRIBUTED else own(path)
    verdict(check_docs.run(path, chosen))


def test_python_snippets_of_distributed_guides_run_with_two_workers():
    assert len(DISTRIBUTED) >= 4
    with check_docs.workers():
        for path in DISTRIBUTED:
            verdict(check_docs.run(path, own(path, python=True)))


def test_links_versions_and_copies():
    assert check_docs.versions() == []
    for path in check_docs.documents() + [ROOT / "CHANGELOG.md", ROOT / "docs/API_INDEX.md"]:
        assert check_docs.links(path)[0] == []


def test_large_corpora_are_exactly_the_packaged_examples():
    for name, count in (("COMPLETE_EXAMPLE_CORPUS_800.md", 800), ("PROGRAM_CORPUS_250.md", 250)):
        rows = check_docs.snippets(ROOT / "docs" / name)
        assert len(rows) == count and all(check_docs.normal(s) in EXAMPLES for _, _, s in rows)


def test_api_index_names_every_public_function():
    text = (ROOT / "docs/API_INDEX.md").read_text(encoding="utf-8")
    fresh = load("build_api_index").build()

    def names(t):  # signatures print differently between Python versions
        module, out = "", set()
        for line in t.splitlines():
            if line.startswith("## "):
                module = line[3:]
            elif line.startswith("- `"):
                out.add((module, line[3:].split("(")[0].split("`")[0]))
        return out
    assert names(text) == names(fresh) and len(names(text)) > 1400


def test_the_checker_itself_notices_mistakes(tmp_path):
    page = tmp_path / "page.md"
    page.write_text("# Title\n\n```python\nx = 1\n```\n\n```python\nassert x == 1\n```\n\n```python\nassert x == 2\n```\n\n```sansqrit\nprint(nothing)\n```\n\n```bash\nsansqrit no-such\n"
                    "```\n\n```bash\nsansqrit worker --host 0.0.0.0\n```\n\n```bash\npip install sansqrit[nothing]\n```\n\n```bash\nfrobnicate\n```\n\n```json\n{\n```\n\n```bash\nsansqrit doctor\n```\n\n"
                    "```python\nimport pennylane_missing_module\n```\n", encoding="utf-8")
    rows = check_docs.run(page)
    assert [bool(r["problem"]) for r in rows] == [False, False, True, True, True, True, True, True, True, False, True]
    assert "without --token" in rows[5]["problem"] and "no extra" in rows[6]["problem"] and not any(r["missing"] for r in rows)
    page.write_text("# A `Title`, here\n\n[ok](#a-title-here) [bad](#nothing) [gone](missing.md) [web](https://example.org/x)\n", encoding="utf-8")
    check_docs.ROOT, keep = tmp_path, check_docs.ROOT
    try:
        problems, web = check_docs.links(page)
    finally:
        check_docs.ROOT = keep
    assert len(problems) == 2 and web == {"https://example.org/x"}


def test_numbers_typed_in_excel_are_accepted(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    from sansqrit.business_wizard import create_template, run_workbook
    path = tmp_path / "r.xlsx"
    create_template("optimization.knapsack", path, example={"values": [6, 5, 4], "weights": [3, 2, 2]})
    book = openpyxl.load_workbook(path)
    for row in book["Request"].iter_rows(min_row=3):
        if row[0].value == "capacity":
            row[1].value = 4
    book.save(path)
    assert run_workbook(path, dry_run=False).objective == sansqrit.run("optimization.knapsack", values=[6, 5, 4], weights=[3, 2, 2], capacity=4).objective == 9


def test_only_addresses_that_cannot_exist_are_not_requested():
    never = ["https://login.example.com", "http://127.0.0.1:4318/v1/traces", "http://localhost:8080", "https://a.test/x", "https://EXAMPLE.org"]
    real = ["https://example.company.com", "https://github.com/example", "https://notexample.com", "https://arxiv.org/abs/1403.2975", "https://latest"]
    assert all(map(check_docs.nowhere, never)) and not any(map(check_docs.nowhere, real))
