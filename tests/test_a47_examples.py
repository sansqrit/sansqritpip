"""Every Python example runs and its own checks hold."""
import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_examples", ROOT / "tools" / "run_examples.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
FILES = sorted(runner.FOLDER.rglob("*.py"))


def test_there_are_at_least_500_different_examples():
    assert len(FILES) >= 500
    assert len({f.read_text(encoding="utf-8") for f in FILES}) == len(FILES)


@pytest.mark.parametrize("path", FILES, ids=[f"{f.parent.name}/{f.stem}" for f in FILES])
def test_example(path):
    absent = runner.missing(path)
    if absent:
        pytest.skip("needs " + ", ".join(absent))
    assert "assert" in path.read_text(encoding="utf-8")
    runner.run(path)
