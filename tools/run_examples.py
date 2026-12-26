"""Run the Python examples and report those that fail.

    python tools/run_examples.py                        every example under examples/python
    python tools/run_examples.py examples/python/qec    one folder or file

Each example runs in an empty folder of its own, with its own Sansqrit home, so it cannot read or leave anything of yours.
A first line such as ``# needs: qiskit`` skips the example when that package is not installed.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import pathlib
import runpy
import sys
import tempfile
import time

FOLDER = pathlib.Path(__file__).resolve().parents[1] / "examples" / "python"


def missing(path: pathlib.Path) -> list[str]:
    """Packages named in the ``# needs:`` line of an example that are not installed."""
    for line in path.read_text(encoding="utf-8").splitlines()[:8]:
        if line.startswith("# needs:"):
            return [m.strip() for m in line.split(":", 1)[1].split(",") if importlib.util.find_spec(m.strip()) is None]
    return []


def run(path: pathlib.Path) -> str:
    """Run one example and give what it printed. An example fails by raising."""
    names = ("SANSQRIT_HOME", "SANSQRIT_WORKSPACE")  # where it keeps its records, and where it may read and write files
    before, saved, out = os.getcwd(), {n: os.environ.get(n) for n in names}, io.StringIO()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
        try:
            os.chdir(work)
            os.environ.update({n: work for n in names})
            with contextlib.redirect_stdout(out):
                runpy.run_path(str(path), run_name="__main__")
        finally:
            os.chdir(before)
            for n, value in saved.items():
                if value is None:
                    os.environ.pop(n, None)
                else:
                    os.environ[n] = value
    return out.getvalue()


def main(arguments: list[str]) -> int:
    chosen = [pathlib.Path(a).resolve() for a in arguments] or [FOLDER]
    files = [f for c in chosen for f in ([c] if c.is_file() else sorted(c.rglob("*.py")))]
    failed, skipped = [], 0
    for path in files:
        if missing(path):
            skipped += 1
            continue
        start = time.perf_counter()
        try:
            run(path)
        except (Exception, SystemExit) as exc:
            failed.append(path)
            print(f"FAILED {path.name}: {type(exc).__name__}: {str(exc)[:300]}")
        seconds = time.perf_counter() - start
        if seconds > 5:
            print(f"SLOW {path.name}: {seconds:.1f} s")
    print(f"{len(files) - len(failed) - skipped} passed, {len(failed)} failed, {skipped} skipped")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
