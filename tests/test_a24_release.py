"""Release data of Alpha 24, and the rule that only known modules may run Sansqrit programs."""
import ast
import inspect
from pathlib import Path

import pytest

import sansqrit as sq
from sansqrit import catalog
from sansqrit.catalog.status_a24 import CHANGES
from sansqrit.errors import SansqritError
from sansqrit.isolation_a22 import run_isolated


def test_version_and_rows():
    rows = {r["id"]: r for r in catalog.rows()}
    assert sq.__version__ == "2.0.0a24" and len(CHANGES) == 43
    assert all(rows[k]["status"] == "available" and rows[k]["apis"] == v[1] and rows[k]["note"] == v[2] for k, v in CHANGES.items())


def test_new_names_load_from_the_package():
    for name, (module, attr) in sq._LAZY_EXPORTS.items():
        if "_a24" in module:
            assert getattr(sq, name).__module__.endswith(module.lstrip(".")) and attr == name


def test_only_known_modules_run_programs():
    """A new surface (service, spreadsheet, REST, MCP) has to go through ``run_isolated``."""
    root = Path(inspect.getfile(sq)).parent
    found = set()
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            name = node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else node.name if isinstance(node, ast.alias) else None
            if name in {"run_code", "run_file", "exec", "eval"}:
                found.add(path.relative_to(root).as_posix())
    # cli runs files that its user names; dsl holds the guarded interpreter; isolation_a22 calls it in the restricted process
    assert found <= {"cli.py", "dsl.py", "isolation_a22.py", "__init__.py"}, found
    with pytest.raises(SansqritError):
        run_isolated("import os")
