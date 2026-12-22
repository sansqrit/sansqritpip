"""Run every 20th bundled .sq example (the full corpus is run by scripts/run_examples.py)."""
from pathlib import Path

import pytest

EXAMPLES = sorted((Path(__file__).resolve().parents[1] / "examples").glob("*.sq"))


@pytest.mark.parametrize("path", EXAMPLES[::20], ids=lambda p: p.name)
def test_example_runs(path, tmp_path):
    from sansqrit.dsl import run_code
    run_code(path.read_text(encoding="utf-8"), filename=str(path))
