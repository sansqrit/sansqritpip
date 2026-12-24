"""Release data of Alpha 29."""
import importlib

import sansqrit as sq
from sansqrit import catalog
from sansqrit.catalog.status_a29 import CHANGES


def test_version_and_rows():
    rows = {r["id"]: r for r in catalog.rows()}
    assert len(CHANGES) == 20
    assert all(rows[k]["status"] == "available" and rows[k]["apis"] == v[1] and rows[k]["note"] == v[2] for k, v in CHANGES.items())
    assert rows["CMP-126"]["status"] != "available"  # CUDA-Q was not run; Quil was first checked with pyQuil in Alpha 42 (test_a42_interop.py)


def test_every_named_function_exists_without_other_packages():
    for _, apis, _ in CHANGES.values():
        for a in apis:
            if a.startswith("tools/"):
                continue
            _, module, *names = a.split(".")
            x = importlib.import_module("sansqrit." + module)
            for n in names:
                x = getattr(x, n)


def test_new_names_load_from_the_package():
    assert sq.to_qir.__module__ == "sansqrit.qir_a29" and sq.TensorTrain.__name__ == "Train" and sq.frame_sample.__module__ == sq.StabilizerState.__module__ == "sansqrit.sampler_a29"
    assert sq.zx_simplify.__module__ == sq.check_equivalence.__module__ == "sansqrit.bridges_a29" and sq.circuit_diagram.__module__ == sq.compare_forms.__module__ == "sansqrit.structures_a29"
