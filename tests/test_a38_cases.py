"""Industry questions in chemistry and materials: every case runs, names its reference, and reports what it cannot do."""
import math

import numpy as np
import pytest

from sansqrit import chemistry_cases_a38 as cases
from sansqrit.chemistry_a38 import KJ, energy, optimise, slopes, thermal_correction
from sansqrit.errors import ValidationError

FAST = ("IND-014", "IND-015", "IND-019", "IND-028", "IND-033", "IND-034", "IND-043", "IND-085")
REACTIONS = ("IND-027", "IND-029", "IND-042", "IND-049", "IND-087", "IND-103")


def check(r):
    assert {"id", "title", "quantity", "unit", "reference", "rows", "resources", "constraints", "best_classical", "best_quantum", "quantum_is_closer", "seconds"} <= set(r)
    assert r["reference"]["source"] and len(r["constraints"]) >= 2
    assert any(x["quantum"] for x in r["rows"]) and any(not x["quantum"] for x in r["rows"])
    for x in r["rows"]:
        assert all(math.isfinite(x[k]) and x[k] >= 0 for k in ("standard_error", "seconds", "cost")) and math.isfinite(x["error"])
        assert not x["quantum"] or x["standard_error"] > 0 or r["id"] == "IND-033"
    q = r["resources"]
    assert q["qubits"] > 0 and q["cnots"] > 0 and q["shots"] > 0 and q["settings"] > 0
    best = {x["method"]: x for x in r["rows"]}
    a, b = best[r["best_quantum"]], best[r["best_classical"]]
    assert r["quantum_is_closer"] == (abs(a["error"]) + a["standard_error"] < abs(b["error"]))
    return best


def test_every_case_is_covered():
    assert set(FAST + REACTIONS) == set(cases.CASES)


@pytest.mark.parametrize("id", FAST)
def test_cases_on_small_systems(id):
    r = cases.chemistry_case(id, quick=True, shots=100_000)
    rows = check(r)
    if id in ("IND-014", "IND-015", "IND-028", "IND-034", "IND-043"):
        assert abs(rows["quantum, phase estimation"]["error"]) < 1.5  # kJ/mol, from the resolution of the register
    if id == "IND-015":
        assert rows["PBE"]["error"] < -30 and abs(rows["quantum, variational circuit"]["error"]) < 1  # known failure of PBE
        assert r["larger_basis"]["value"] == pytest.approx(42.5, abs=0.5)
    if id == "IND-085":
        assert rows["PBE"]["error"] < -5 and abs(rows["quantum, variational circuit"]["error"]) < 0.05
    if id == "IND-019":
        assert abs(rows["quantum, subspace"]["error"]) < 0.1


def test_a_reaction_with_a_measured_reference():
    r = cases.chemistry_case("IND-087", basis="6-31G", shots=100_000)
    rows = check(r)
    assert r["reference"]["value"] == pytest.approx(-162.1, abs=0.5) and "NIST" in r["reference"]["source"]
    direct = 2 * energy(cases.molecule("NH3"), "PBE", "6-31G")["energy"] - energy(cases.molecule("N2"), "PBE", "6-31G")["energy"] - 3 * energy(cases.molecule("H2"), "PBE", "6-31G")["energy"]
    assert rows["PBE"]["value"] == pytest.approx(direct * KJ, abs=1e-3)
    assert r["resources"]["qubits"] == 16 and not r["quantum_is_closer"]


def test_a_binding_energy_against_coupled_cluster():
    r = cases.chemistry_case("IND-042", basis="6-31G", shots=100_000)
    rows = check(r)
    assert rows["CCSD(T)"]["value"] < -100 and abs(rows["quantum, variational circuit"]["value"] - rows["CCSD(T)"]["value"]) < 12


def test_stored_shapes_and_frequencies_can_be_calculated_again():
    data = cases._data()["molecules"]
    for name in ("H2", "HF", "H2O"):
        m = cases.molecule(name)
        assert abs(slopes(m, "HF", "6-31G*")).max() < 3e-4
        assert optimise(m, "HF", "6-31G*")["steps"] <= 1
    from sansqrit.chemistry_a38 import vibrations
    for name in ("H2", "HF"):
        assert np.allclose(vibrations(cases.molecule(name), "HF", "6-31G*")["frequencies"], data[name]["frequencies"], atol=1)
    assert thermal_correction(cases.molecule("H"), []) == pytest.approx(2.5 * 3.166811563e-6 * 298.15)
    with pytest.raises(ValidationError):
        cases.molecule("C60")


def test_the_lesson_reproduces_published_numbers():
    r = cases.drug_discovery_lesson()
    assert r["passed"] and [x["step"] for x in r["steps"]] == list(range(1, 8))
    noise = r["steps"][4]
    assert noise["standard_error"] > 0 and noise["shots_for_chemical_accuracy"] > noise["shots"]
    assert -8 < r["steps"][5]["value"] < -3 and r["steps"][5]["standard_error"] > 1
    assert all(x["lesson"] and x["source"] for x in r["steps"])


def test_wrong_settings_are_refused():
    for bad in (lambda: cases.chemistry_case("IND-999"), lambda: cases.chemistry_case("IND-033", shots=10), lambda: cases.chemistry_case("IND-033", price_per_hour=-1), lambda: cases.chemistry_case("IND-033", seed=0.5)):
        with pytest.raises(ValidationError):
            bad()


# ---------------------------------------------------------------- the release
def test_version_and_rows():
    import importlib

    import sansqrit as sq
    from sansqrit import catalog
    from sansqrit.catalog.status_a38 import CHANGES
    rows = {r["id"]: r for r in catalog.rows()}
    assert sq.__version__ == "2.0.0a38" and len(CHANGES) == 29
    assert all(rows[k]["status"] == v[0] == "available" and rows[k]["apis"] == v[1] and rows[k]["note"] == v[2] and len(v[2]) <= 240 for k, v in CHANGES.items())
    for _, apis, _ in CHANGES.values():
        for a in apis:
            _, module, name = a.split(".")
            assert getattr(importlib.import_module("sansqrit." + module), name)
    for name in ("Molecule", "chemistry_case", "molecule_energy", "qubit_problem"):
        assert callable(getattr(sq, name))
