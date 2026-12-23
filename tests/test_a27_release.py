"""Release data of Alpha 27."""
import importlib

import sansqrit as sq
from sansqrit import catalog
from sansqrit.catalog.status_a27 import CHANGES


def test_version_and_rows():
    rows = {r["id"]: r for r in catalog.rows()}
    assert sq.__version__ == "2.0.0a27" and len(CHANGES) == 49
    assert all(rows[k]["status"] == "available" and rows[k]["apis"] == v[1] and rows[k]["note"] == v[2] for k, v in CHANGES.items())


def test_every_named_function_exists():
    for _, apis, _ in CHANGES.values():
        for a in apis:
            if not a.startswith("tools/"):
                _, module, *names = a.split(".")
                x = importlib.import_module("sansqrit." + module)
                for n in names:
                    x = getattr(x, n)


def test_new_names_load_from_the_package():
    assert sq.SmxFile.__module__ == "sansqrit.smx_a27" and sq.write_smx.__module__ == "sansqrit.smx_a27" and sq.lower_circuit.__module__ == "sansqrit.lower_a27"
