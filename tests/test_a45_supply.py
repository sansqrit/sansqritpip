"""V2-176, COM-036 (dependencies, data and redistribution) and AR-302 (experiments with baselines)."""
import zipfile

import pytest

from sansqrit.errors import UnknownFunctionError, ValidationError, VerificationError
from sansqrit.research_a45 import list_experiments, run_experiment
from sansqrit.supply_a45 import data_inventory, main, release_review, review_wheel


def test_every_data_file_has_a_source_and_a_licence():
    inventory = data_inventory()
    assert inventory["undeclared"] == [] and len(inventory["files"]) >= 15
    assert all(f["source"] and f["license"] for f in inventory["files"])


def test_the_installed_release_is_admitted_and_others_are_not():
    pytest.importorskip("packaging")
    import importlib.metadata
    try:
        importlib.metadata.distribution("sansqrit")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("sansqrit is not installed as a package")
    review = release_review()
    assert review["report"]["passes"], (review["report"]["excluded"], review["report"]["unknown"])
    assert any(c.startswith("pkg:pypi/numpy@") for c in review["components"])
    strict = release_review(allowed=("MIT",))["report"]
    assert not strict["passes"] and {x["name"].lower() for x in strict["excluded"] + strict["unknown"]} >= {"numpy", "scipy"}


def wheel(path, members):
    with zipfile.ZipFile(path, "w") as z:
        for name, text in members.items():
            z.writestr(name, text)
    return path


def test_what_a_wheel_redistributes(tmp_path):
    good = {"sansqrit/__init__.py": "", "sansqrit/data/basis_sets_a38.json": "Redistribution and use in source and binary forms",
            "sansqrit-1.dist-info/METADATA": "", "sansqrit-1.dist-info/licenses/LICENSE": "MIT"}
    result = review_wheel(wheel(tmp_path / "a.whl", good))
    assert result["passes"] and result["third_party_data"] == ["data/basis_sets_a38.json"]
    for extra, word in (({"numpy/core.py": ""}, "not part"), ({"sansqrit/x.pyd": ""}, "binary"), ({"sansqrit/data/other.json": "{}"}, "no declared"),
                        ({"sansqrit/data/basis_sets_a38.json": "{}"}, "notice")):
        result = review_wheel(wheel(tmp_path / "b.whl", {**good, **extra}))
        assert not result["passes"] and word in result["problems"][0]
    without = {k: v for k, v in good.items() if "LICENSE" not in k}
    assert "no LICENSE" in review_wheel(wheel(tmp_path / "c.whl", without))["problems"][0]
    with pytest.raises(ValidationError):
        review_wheel(wheel(tmp_path / "d.whl", {}))
    with pytest.raises(VerificationError):
        main(["wheel", str(tmp_path / "c.whl")])


def test_experiments_agree_with_their_baselines():
    assert set(list_experiments()) == {"grover", "phase_estimation", "quantum_walk", "swap_test"}
    for name in list_experiments():
        a, b = run_experiment(name, seed=5), run_experiment(name, seed=5)
        assert a == b and a["assumptions"] and a["baseline"]["method"] and a["resources"]
    g = run_experiment("grover", bits=10, seed=2)
    assert g["result"]["success_probability"] > 0.99 and g["resources"]["oracle_calls_per_shot"] == 25 and g["result"]["hits"] > 190
    p = run_experiment("phase_estimation", bits=10, seed=1)
    assert p["result"]["error"] <= p["result"]["error_bound"] and abs(p["result"]["phase"] - p["baseline"]["phase"]) % 1 < 1e-3
    w = run_experiment("quantum_walk", steps=200)
    assert w["result"]["spread"] > 5 * w["baseline"]["spread"] and abs(w["baseline"]["spread"] / w["baseline"]["theory"] - 1) < 0.03
    s = run_experiment("swap_test", shots=1_000_000, seed=3)
    assert s["result"]["error"] < 5 * s["result"]["standard_error"] + 1e-9


def test_experiment_refusals():
    with pytest.raises(UnknownFunctionError):
        run_experiment("teleport")
    for bad in (dict(bits=1), dict(bits=2.5), dict(seed=-1), dict(colour="red")):
        with pytest.raises(ValidationError):
            run_experiment("grover", **bad)
