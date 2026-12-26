"""Chemistry and materials questions answered by a simulated quantum computer and by the usual classical methods, side by side.

Every case names its public reference, runs the classical method that people would use today, and reports error, time, cost and
statistical uncertainty of both. The molecules are small models of the industrial question; ``constraints`` says what is missing.
The quantum results come from a simulation without hardware noise.

Reference enthalpies: NIST Chemistry WebBook (https://webbook.nist.gov), Chase 1998, and Dzidic and Kebarle 1970 for the lithium ion.
"""
from __future__ import annotations

import json
import math
import time
from functools import lru_cache
from importlib import resources
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .chemistry_a38 import EV, KCAL, KJ, Molecule, active_space_dmrg, balance, combine_errors, energy, mean_field, qubit_problem, rate, sampled_energy, thermal_correction
from .correlation_a38 import Determinants, core_orbitals, eom_ccsd, mp2
from .errors import ValidationError
from .quantum_chemistry_a38 import cluster_energy, excited_energies, phase_estimation, phase_estimation_cost
from .scf_a38 import BOHR

CASES: dict[str, tuple[str, str, Callable]] = {}
IDEAL = "the quantum computer is simulated without noise"
SMALL = "a small gas-phase or model system, not the industrial material; no screening, transport or lifetime is predicted"


def _case(id, title, quantity):
    def add(f):
        CASES[id] = (title, quantity, f)
        return f
    return add


@lru_cache(maxsize=1)
def _data() -> dict[str, Any]:
    return json.loads(resources.files("sansqrit").joinpath("data/chemistry_cases_a38.json").read_text(encoding="utf-8"))


def molecule(name: str) -> Molecule:
    """A molecule of the cases, at its lowest-energy shape for the method given in the data file."""
    shapes = _data()["molecules"]
    if name not in shapes:
        raise ValidationError(f"there is no molecule {name!r}; choose from {', '.join(shapes)}")
    m = shapes[name]
    return Molecule(tuple(m["symbols"]), tuple(map(tuple, m["places"])), m["charge"], m["unpaired"], name=name)


class _Table:
    """Collects one row per method, with errors against the reference in the unit of the case."""

    def __init__(self, reference: float, unit: float, price_per_hour: float):
        self.reference, self.unit, self.price, self.rows = reference, unit, price_per_hour, []

    def add(self, method, value, seconds, *, quantum=False, standard_error=0.0, **more):
        self.rows.append({"method": method, "value": value * self.unit, "error": (value - self.reference) * self.unit, "standard_error": standard_error * self.unit,
                          "seconds": seconds, "cost": seconds / 3600 * self.price, "quantum": quantum, **more})


def _outside(problem) -> float:
    """MP2 correlation of the orbitals that the active space leaves out."""
    s = problem["mean_field"]
    frozen, size, core = problem["core_orbitals"], problem["spin_orbitals"] // 2, core_orbitals(problem["mean_field"])
    if frozen + size == len(s.basis_functions) and frozen == core:
        return 0.0
    if not s.restricted:
        raise ValidationError("a molecule with unpaired electrons needs all orbitals above the 1s shells in its active space")
    n, g = problem["alpha"], problem["two_body"]
    fock = problem["one_body"] + 2 * np.einsum("pqii->pq", g[:, :, :n, :n]) - np.einsum("piiq->pq", g[:, :n, :n])
    e, u = zip(*(np.linalg.eigh(fock[k, k]) for k in (slice(0, n), slice(n, None))))
    e = np.concatenate(e)
    x = np.einsum("iajb,ik,ac,jl,bd->klcd", g[:n, n:, :n, n:], u[0], u[1], u[0], u[1], optimize=True)
    part = np.sum(x * (2 * x - x.transpose(0, 1, 3, 2)) / (e[:n, None, None, None] + e[None, :n, None, None] - e[None, None, n:, None] - e[None, None, None, n:]))
    return mp2(s, frozen=core)["correlation"] - float(part)


def _valence(mol: Molecule, atoms: Sequence[int] | None = None) -> list[tuple[int, str]]:
    """The atomic orbitals of the outer shell, for all atoms or some of them."""
    return [(k, x) for k, s in enumerate(mol.symbols) if atoms is None or k in atoms for x in (("1s",) if s == "H" else ("2s", "2p"))]


def _quantum(mol: Molecule, basis: str, space, shots: int, seed: int, *, qpe: bool = True) -> dict[str, Any]:
    """Energy of one molecule from the variational circuit and from phase estimation, each with MP2 outside the active space.

    ``space`` is None for all orbitals above the 1s shells, (frozen, active), a list of atomic orbitals, or an empty list for MP2 alone.
    """
    began = time.perf_counter()
    outer = mol.electrons - 2 * sum(s != "H" for s in mol.symbols)
    if outer <= 1 or space == []:
        e = energy(mol, "HF" if outer <= 1 else "MP2", basis)["energy"]
        return {"cluster": e, "error": 0.0, "phase": e, "phase_error": 0.0, "seconds": time.perf_counter() - began, "phase_seconds": 0.0, "qubits": 0, "cnots": 0, "settings": 0, "problem": None}
    p = qubit_problem(mol, basis, **({} if space is None else {"targets": space} if isinstance(space, list) else {"frozen": space[0], "active": space[1]}))
    rest = _outside(p)
    run = cluster_energy(p)
    if not run["converged"]:
        raise ValidationError(f"the circuit for {mol.name} was not trained to the end")
    state = run["ansatz"].state(run["theta"])
    noise = sampled_energy(p["qubit_hamiltonian"], run["ansatz"].qubit_state(state), shots, seed=seed)
    out = {"cluster": run["energy"] + rest, "error": noise["error"], "seconds": time.perf_counter() - began, "qubits": run["qubits"], "cnots": run["cnots"], "settings": noise["settings"],
           "problem": p, "active_error": run["error"], "exact": p["active_space_energy"] + rest}
    if qpe:
        began = time.perf_counter()
        bits = max(4, math.ceil(math.log2(2 * p["one_norm"] / 4e-4)))
        r = phase_estimation(p, bits=min(24, bits), state=state / np.linalg.norm(state), seed=seed)
        out |= {"phase": r["energy"] + rest, "phase_error": r["resolution"] / math.sqrt(12), "phase_seconds": time.perf_counter() - began, "bits": r["bits"], "ground_weight": r["ground_weight"]}
    return out


def _resources(runs: Mapping[str, Any], shots: int) -> dict[str, Any]:
    big = max((r for r in runs.values() if r["problem"]), key=lambda r: r["problem"]["one_norm"] * r["qubits"], default=None)
    out = {"qubits": max(r["qubits"] for r in runs.values()), "cnots": max(r["cnots"] for r in runs.values()), "shots": shots * sum(1 for r in runs.values() if r["problem"]),
           "settings": sum(r["settings"] for r in runs.values())}
    if big:
        cost = phase_estimation_cost(big["problem"])
        out["phase_estimation"] = {"logical": cost["logical"], "physical": {k: {"qubits": v["physical_qubits"], "hours": v["seconds_per_shot"] / 3600} for k, v in cost["physical"].items()}}
    return out


def _reaction(reaction: str, spaces: Mapping[str, Any], basis: str, reference: float | str, source: str, o, *, methods=("HF", "PBE", "PBE0", "CCSD(T)"),
              molecules: Mapping[str, Molecule] | None = None, unit: float = KJ) -> dict[str, Any]:
    mols = dict(molecules) if molecules else {n: molecule(n) for n in spaces}
    net = balance(reaction, mols)
    classical, seconds = {}, {}
    for method in methods:
        found = {n: energy(mols[n], method, basis, **({"broken_symmetry": True} if mols[n].unpaired and len(mols[n].symbols) > 2 and method != "HF" and method not in ("CCSD(T)", "FCI") else {})) for n in net}
        classical[method] = sum(c * found[n]["energy"] for n, c in net.items())
        seconds[method] = sum(r["seconds"] for r in found.values())
    target = classical[reference] if isinstance(reference, str) else reference
    t = _Table(target, unit, o["price_per_hour"])
    for method in methods:
        t.add(method, classical[method], seconds[method], reference=method == reference)
    runs = {n: _quantum(mols[n], basis, spaces.get(n), o["shots"], o["seed"] + k) for k, n in enumerate(net)}
    for name, value, error, spent in (("quantum, variational circuit", "cluster", "error", "seconds"), ("quantum, phase estimation", "phase", "phase_error", "phase_seconds")):
        total = combine_errors({n: (runs[n][value], runs[n][error]) for n in net}, net)
        extra = 0.0 if value == "cluster" else sum(r["seconds"] for r in runs.values())
        t.add(name, total["value"], sum(r[spent] for r in runs.values()) + extra, quantum=True, standard_error=total["error"])
    return {"reaction": reaction, "basis": basis, "reference": {"value": target * unit, "source": source}, "rows": t.rows, "resources": _resources(runs, o["shots"])}


def _measured(reaction: str, names: Sequence[str], enthalpy: float) -> float:
    """Reaction energy between bare molecules in hartree from a measured enthalpy in kJ/mol at 298 K."""
    net = balance(reaction, {n: molecule(n) for n in names})
    heat = {n: thermal_correction(molecule(n), [SCALE * f for f in _data()["molecules"][n]["frequencies"]]) for n in net}
    return enthalpy / KJ - sum(c * heat[n] for n, c in net.items())


SCALE = 0.9  # Hartree-Fock frequencies are about a tenth too high
THERMAL = "measured enthalpies are turned into energies with Hartree-Fock frequencies times 0.9; this leaves an uncertainty of a few kJ/mol"
SPACE = "the active space holds the outer atomic orbitals; everything else is treated with MP2"


# ------------------------------------------------------------------ energies of single molecules
def _space_rows(title, problems, o, *, others) -> dict[str, Any]:
    """Average errors over several molecules or distances, each against the exact energy of the same orbitals."""
    seconds, wrong, noise, runs, detail = {}, {}, {}, {}, []
    for k, (name, mol, basis, space) in enumerate(problems):
        q = _quantum(mol, basis, space, o["shots"], o["seed"] + k)
        exact, runs[name] = q["exact"], q
        found = {"quantum, variational circuit": (q["cluster"], q["seconds"], q["error"]), "quantum, phase estimation": (q["phase"], q["seconds"] + q["phase_seconds"], q["phase_error"])}
        for method, f in others.items():
            began = time.perf_counter()
            e = f(mol, basis, q["problem"])
            found[method] = (e, time.perf_counter() - began, 0.0)
        for method, (e, spent, error) in found.items():
            seconds[method] = seconds.get(method, 0.0) + spent
            wrong.setdefault(method, []).append(e - exact)
            noise.setdefault(method, []).append(error)
        detail.append({"name": name, "exact": exact, **{m: e - exact for m, (e, _, _) in found.items()}})
    t = _Table(0.0, KJ, o["price_per_hour"])
    for method in [*others, *(m for m in wrong if m not in others)]:
        t.add(method, float(np.mean(np.abs(wrong[method]))), seconds[method], quantum=method.startswith("quantum"), standard_error=float(np.mean(noise[method])), largest_error=float(np.max(np.abs(wrong[method]))) * KJ)
    return {"basis": problems[0][2], "reference": {"value": 0.0, "source": "exact diagonalisation (FCI) with the same orbitals"}, "rows": t.rows, "instances": detail, "resources": _resources(runs, o["shots"])}


@_case("IND-014", "Active-space electronic structure", "mean absolute energy error")
def _electronic(o):
    line = lambda a, b, d: Molecule((a, b), ((0, 0, 0), (0, 0, d)), name=f"{a}{b} {d} A")
    water = molecule("H2O")
    problems = [("LiH", line("Li", "H", 1.6), "STO-3G", None), ("LiH stretched", line("Li", "H", 3.0), "STO-3G", None), ("H2O", water, "STO-3G", None),
                ("N2", line("N", "N", 1.1), "STO-3G", (2, 8)), ("N2 stretched", line("N", "N", 1.8), "STO-3G", (2, 8))]
    if o["quick"]:
        problems = problems[:3]
    return _space_rows("energies", problems, o, others={"CCSD(T)": lambda m, b, p: energy(m, "CCSD(T)", b)["energy"]}) | {"constraints": [SMALL, IDEAL, "minimal basis set: errors are measured within the same orbitals, not against experiment"]}


@_case("IND-028", "Nitrogen fixation: breaking the bond of N2", "mean absolute energy error")
def _nitrogen(o):
    problems = [(f"N2 {d} A", Molecule("NN", ((0, 0, 0), (0, 0, d)), name=f"N2 {d}"), "STO-3G", (4, 6)) for d in ((1.1, 2.0) if o["quick"] else (1.1, 1.6, 2.0, 2.6))]
    train = {f"DMRG, bond {m}": (lambda mol, b, p, m=m: active_space_dmrg(p, bonds=[m])[0]["energy"] + _outside(p)) for m in ((8, 64) if o["quick"] else (8, 32, 64))}
    return _space_rows("energies", problems, o, others=train) | {"constraints": [SMALL, IDEAL, "six electrons in six orbitals; the iron-molybdenum cofactor of the enzyme needs more than fifty orbitals", "the energies include MP2 for the other orbitals, which cancels in the errors"]}


@_case("IND-043", "Hydrogen catalysts: a beryllium atom opening H2", "mean absolute energy error")
def _hydrogen(o):
    # The path of Purvis, Shepard, Brown and Bartlett (1983): H at (x, +-y) with y = 2.54 - 0.46 x bohr.
    points = (0.0, 2.75, 4.0) if o["quick"] else (0.0, 1.0, 2.0, 2.5, 2.75, 3.0, 4.0)
    problems = []
    for x in points:
        y = 2.54 - 0.46 * x
        problems.append((f"x = {x} bohr", Molecule(("Be", "H", "H"), ((0, 0, 0), (x * BOHR, y * BOHR, 0), (x * BOHR, -y * BOHR, 0)), name=f"BeH2 {x}"), "STO-3G", None))
    return _space_rows("energies", problems, o, others={"CCSD(T)": lambda m, b, p: energy(m, "CCSD(T)", b)["energy"]}) | {"constraints": [SMALL, IDEAL, "one metal atom and one H2 molecule in a minimal basis set; no surface and no coverage"]}


@_case("IND-019", "Excited states", "mean absolute error of the three lowest excitations")
def _excited(o):
    mols = [Molecule(("Li", "H"), ((0, 0, 0), (0, 0, 1.6)), name="LiH")] + ([] if o["quick"] else [molecule("H2O"), molecule("BeH2")])
    wrong, noise, seconds, detail, size = {"EOM-CCSD": [], "quantum, subspace": []}, [], {"EOM-CCSD": 0.0, "quantum, subspace": 0.0}, [], 0
    runs = {}
    for k, m in enumerate(mols):
        first = mean_field(m)
        began = time.perf_counter()
        cc = eom_ccsd(first, frozen=core_orbitals(first), states=3)
        middle = time.perf_counter()
        p = qubit_problem(m)
        run = cluster_energy(p)
        q = excited_energies(p, run, states=3)
        end = time.perf_counter()
        state = run["ansatz"].qubit_state(run["ansatz"].state(run["theta"]))
        s = sampled_energy(p["qubit_hamiltonian"], state / np.linalg.norm(state), o["shots"], seed=o["seed"] + k)
        noise.append(s["error"] * math.sqrt(2))  # a difference of two energies measured alike
        runs[m.name] = {"problem": p, "qubits": run["qubits"], "cnots": run["cnots"], "settings": s["settings"]}
        seconds["EOM-CCSD"] += middle - began
        seconds["quantum, subspace"] += end - middle
        wrong["EOM-CCSD"] += list(np.sort(cc["excitation"]) - np.sort(q["exact"]))
        wrong["quantum, subspace"] += list(np.sort(q["excitation"]) - np.sort(q["exact"]))
        size = max(size, q["dimension"])
        detail.append({"name": m.name, "exact_ev": (np.sort(q["exact"]) * EV).tolist(), "eom_ccsd_ev": (np.sort(cc["excitation"]) * EV).tolist(), "subspace_ev": (np.sort(q["excitation"]) * EV).tolist()})
    t = _Table(0.0, KJ, o["price_per_hour"])
    for method, w in wrong.items():
        t.add(method, float(np.mean(np.abs(w))), seconds[method], quantum=method.startswith("quantum"), standard_error=float(np.mean(noise)) if method.startswith("quantum") else 0.0, largest_error=float(np.max(np.abs(w))) * KJ)
    return {"basis": "STO-3G", "reference": {"value": 0.0, "source": "exact diagonalisation (FCI) with the same orbitals"}, "rows": t.rows, "instances": detail,
            "resources": _resources(runs, o["shots"]) | {"largest_subspace": size},
            "constraints": [SMALL, IDEAL, "the standard error assumes that both energies of a difference are measured with the same number of shots; noise in the small eigenvalue problem can add more"]}


# ------------------------------------------------------------------ reactions
@_case("IND-015", "Reaction barriers: H + H2 -> H2 + H", "barrier height")
def _barrier(o):
    d = 0.9298
    mols = {"H3": Molecule("HHH", ((0, 0, -d), (0, 0, 0), (0, 0, d)), 0, 1, name="H3"), "H2": Molecule("HH", ((0, 0, 0), (0, 0, 0.7414)), name="H2"), "H": Molecule("H", ((0, 0, 0),), 0, 1, name="H")}
    out = _reaction("H + H2 -> H3", {}, "6-31G", "FCI", "exact diagonalisation (FCI) in the same basis set", o, methods=("HF", "PBE", "PBE0", "CCSD(T)", "FCI"), molecules=mols)
    better = sum(c * energy(mols[n], "FCI", "cc-pVDZ")["energy"] for n, c in {"H3": 1, "H2": -1, "H": -1}.items())
    row = next(r for r in out["rows"] if r["method"].endswith("variational circuit"))
    speed = rate(row["value"] / KJ, math.hypot(row["standard_error"], row["error"]) / KJ)
    return out | {"larger_basis": {"basis": "cc-pVDZ", "method": "FCI", "value": better * KJ}, "rate_factor": speed["factor"],
                  "constraints": [SMALL, IDEAL, "the saddle point is held at H-H distances of 0.9298 A; tunnelling and vibration are not included", "the basis set changes the barrier more than the quantum error does; see larger_basis"]}


def _spaces(names):
    return {n: _valence(molecule(n)) for n in names}


@_case("IND-027", "Catalyst design: methane from carbon monoxide", "reaction energy")
def _methane(o):
    names, text = ["CO", "H2", "CH4", "H2O"], "CO + 3 H2 -> CH4 + H2O"
    return _reaction(text, _spaces(names), o["basis"], _measured(text, names, -74.87 - 241.83 + 110.53), "NIST Chemistry WebBook, enthalpies of formation (Chase 1998)", o) | {
        "constraints": [SMALL, IDEAL, THERMAL, SPACE, "a catalyst changes the speed and not the energy of the reaction; its surface is not modelled"]}


@_case("IND-087", "Fertilizer catalyst research: ammonia synthesis", "reaction energy")
def _ammonia(o):
    names, text = ["N2", "H2", "NH3"], "N2 + 3 H2 -> 2 NH3"
    return _reaction(text, _spaces(names), o["basis"], _measured(text, names, 2 * -45.90), "NIST Chemistry WebBook, enthalpy of formation of ammonia (Chase 1998)", o) | {
        "constraints": [SMALL, IDEAL, THERMAL, SPACE, "the energy of the reaction, not the activity of a catalyst"]}


@_case("IND-042", "Battery electrolytes: a lithium ion taking up water", "binding energy")
def _electrolyte(o):
    names, text = ["Li+", "H2O", "Li(H2O)+"], "Li+ + H2O -> Li(H2O)+"
    return _reaction(text, {"Li+": [], "H2O": _valence(molecule("H2O")), "Li(H2O)+": _valence(molecule("Li(H2O)+"), (1, 2, 3))}, o["basis"], _measured(text, names, -140.0),
                     "NIST Chemistry WebBook: 140 kJ/mol (Dzidic and Kebarle 1970); a later measurement gave 135 +- 8", o) | {
        "constraints": [SMALL, IDEAL, THERMAL, SPACE, "one water molecule instead of an organic solvent; no counter-ion, no bulk liquid"]}


@_case("IND-049", "Battery chemistry: lithium fluoride from its atoms", "reaction energy")
def _fluoride(o):
    names, text = ["Li", "F", "LiF"], "Li + F -> LiF"
    return _reaction(text, {"Li": [], "F": [], "LiF": _valence(molecule("LiF"))}, o["basis"], _measured(text, names, -340.79 - 159.30 - 79.39), "NIST Chemistry WebBook, enthalpies of formation (Chase 1998)", o) | {
        "constraints": [SMALL, IDEAL, THERMAL, SPACE, "gas-phase molecules, not the solid layer on an electrode", "the outer shell of a lone fluorine atom holds no correlation, so the atom is treated with MP2 alone"]}


PI = "the active space holds the pi electrons of carbon dioxide (8 electrons in 6 orbitals); everything else is treated with MP2"


def _pi(atoms, axes):
    return [(k, "2p" + x) for k in atoms for x in axes]


@_case("IND-029", "Carbon capture: carbon dioxide at an amine", "binding energy")
def _amine(o):
    return _reaction("CO2 + NH3 -> CO2 NH3", {"CO2": _pi((0, 1, 2), "xy"), "NH3": [], "CO2 NH3": _pi((0, 1, 2), "yz")}, "6-31G", "CCSD(T)", "CCSD(T) in the same basis set", o) | {
        "constraints": [SMALL, IDEAL, PI, "ammonia stands for the amine and forms a weak complex; no carbamate, no water, no solvent", "the basis sets of the partners overlap, which makes every method bind much too strongly"]}


@_case("IND-103", "Carbon capture materials: carbon dioxide at a lithium site", "binding energy")
def _site(o):
    return _reaction("Li+ + CO2 -> Li(CO2)+", {"Li+": [], "CO2": _pi((0, 1, 2), "xy"), "Li(CO2)+": _pi((1, 2, 3), "xy")}, o["basis"], "CCSD(T)", "CCSD(T) in the same basis set", o) | {
        "constraints": [SMALL, IDEAL, PI, "a bare lithium ion stands for the site of a zeolite or framework; the framework weakens the bond", "no pores, no uptake curve"]}


@_case("IND-034", "Defect energetics: a missing atom in a hydrogen chain", "formation energy")
def _defect(o):
    d, n = 1.0, 6
    row = lambda keep, name: Molecule("H" * len(keep), tuple((0.0, 0.0, d * k) for k in keep), 0, len(keep) % 2, name=name)
    mols = {"chain": row(range(n), "chain"), "vacancy": row([0, 1, 3, 4, 5], "vacancy"), "H": row([0], "H")}
    return _reaction("chain -> vacancy + H", {}, "STO-3G", "FCI", "exact diagonalisation (FCI) in the same basis set", o, methods=("HF", "PBE", "PBE0", "CCSD(T)", "FCI"), molecules=mols) | {
        "constraints": [SMALL, IDEAL, "six atoms at fixed places 1 A apart in a minimal basis set; atoms do not relax around the defect"]}


# ------------------------------------------------------------------ materials
@_case("IND-033", "Correlated materials: the Hubbard chain", "largest error of the spin correlations")
def _hubbard(o):
    from .materials_a38 import hubbard_study
    r = hubbard_study(4 if o["quick"] else 6, 4.0, layers=(1, 2, 4) if o["quick"] else (1, 2, 4, 6), bonds=(4, 16) if o["quick"] else (8, 16, 32), seed=o["seed"])
    rows = [{"method": ("quantum, " if x["quantum"] else "") + x["method"], "value": x["correlation_error"], "error": x["correlation_error"], "energy_error": x["energy_error"],
             "standard_error": 0.5 / math.sqrt(o["shots"]) / 2 if x["quantum"] else 0.0, "seconds": x["seconds"], "cost": x["seconds"] / 3600 * o["price_per_hour"], "quantum": x["quantum"]} for x in r["rows"]]
    return {"unit": "correlation S_z S_z", "reference": {"value": 0.0, "source": "exact diagonalisation of the same chain"}, "rows": rows,
            "resources": {"qubits": r["qubits"], "cnots": max(x.get("two_qubit_gates", 0) for x in r["rows"]), "shots": o["shots"], "settings": 1},
            "constraints": r["assumptions"] + ["a model with one interaction strength; it is not fitted to a named compound", "the standard error is an upper limit: S_z S_z lies between -1/4 and 1/4"]}


@_case("IND-085", "Electronic materials: the band gap of a hydrogen chain", "gap")
def _gap(o):
    n, short, long = (4 if o["quick"] else 6), 0.8, 1.2
    z = np.concatenate([[0.0], np.cumsum([short if k % 2 == 0 else long for k in range(n - 1)])])
    chain = Molecule("H" * n, tuple((0.0, 0.0, float(x)) for x in z), name=f"H{n}")
    p = qubit_problem(chain)
    began = time.perf_counter()
    energies, exact, noise, runs = {}, {}, {}, {}
    for change in (-1, 0, 1):  # one electron less, none, one more, in the same orbitals
        a, b = n // 2 + max(change, 0), n // 2 + min(change, 0)
        space = Determinants(p["one_body"], p["two_body"], a, b, constant=p["constant"])
        e = space.lowest_of_spin(abs(change))[0]
        q = {**p, "alpha": a, "beta": b, "electrons": a + b, "active_space_energy": e}
        run = cluster_energy(q)
        v = run["ansatz"].state(run["theta"])
        s = sampled_energy(p["qubit_hamiltonian"], run["ansatz"].qubit_state(v / np.linalg.norm(v)), o["shots"], seed=o["seed"] + change + 1)
        energies[change], exact[change], noise[change] = run["energy"], e, s["error"]
        runs[str(change)] = {"problem": q if change == 0 else None, "qubits": run["qubits"], "cnots": run["cnots"], "settings": s["settings"]}
    quantum_seconds = time.perf_counter() - began
    gap = lambda e: e[1] + e[-1] - 2 * e[0]
    t = _Table(gap(exact), EV, o["price_per_hour"])
    for method in ("HF", "LDA", "PBE", "PBE0"):
        began = time.perf_counter()
        s = mean_field(chain, method=method)
        if not s.converged:
            raise ValidationError(f"{method} did not converge for the chain")
        t.add(method, float(s.orbital_energies[0][n // 2] - s.orbital_energies[0][n // 2 - 1]), time.perf_counter() - began)
    began = time.perf_counter()
    ions = {c: energy(Molecule(chain.symbols, chain.places, -c, abs(c), name=f"{chain.name} {c:+d}"), "CCSD(T)")["energy"] for c in (-1, 0, 1)}
    t.add("CCSD(T), total energies", gap(ions), time.perf_counter() - began)
    t.add("quantum, variational circuit", gap(energies), quantum_seconds, quantum=True, standard_error=math.sqrt(noise[1] ** 2 + noise[-1] ** 2 + 4 * noise[0] ** 2))
    return {"unit": "eV", "basis": "STO-3G", "reference": {"value": gap(exact) * EV, "source": "exact energies (FCI) with one electron more and one less in the same orbitals"}, "rows": t.rows,
            "resources": _resources(runs, o["shots"]), "constraints": [SMALL, IDEAL, "a finite chain in a minimal basis set; the gap of a solid is smaller", "HF, LDA, PBE and PBE0 use the difference of orbital energies, as band structures do"]}


def chemistry_case(id: str, *, basis: str = "cc-pVDZ", shots: int = 1_000_000, price_per_hour: float = 0.10, seed: int = 0, quick: bool = False) -> dict[str, Any]:
    """Run one case. ``rows`` holds value, error, standard error, seconds and cost of every method in kJ/mol unless ``unit`` says otherwise.

    ``price_per_hour`` is an assumption for one computer core. No price for quantum hardware is assumed: ``resources`` lists the
    qubits, gates, shots and the size of an error-corrected machine instead. ``quantum_is_closer`` is true only when the
    quantum error plus its standard error is below the error of the best classical row; exact diagonalisation is not counted
    there, and it is always possible for molecules this small. ``quick`` uses fewer points where a case has several.
    """
    if id not in CASES:
        raise ValidationError(f"there is no case {id!r}; choose from {', '.join(sorted(CASES))}")
    if type(shots) is not int or not 10_000 <= shots <= 10 ** 9 or not price_per_hour >= 0 or type(seed) is not int:
        raise ValidationError("10,000 to 10^9 shots, a price of at least 0 and a whole-number seed are required")
    title, quantity, run = CASES[id]
    began = time.perf_counter()
    out = run({"basis": basis, "shots": shots, "price_per_hour": price_per_hour, "seed": seed, "quick": bool(quick)})
    classical = [r for r in out["rows"] if not r["quantum"] and not r.get("reference") and r["method"] != "FCI"]
    quantum = [r for r in out["rows"] if r["quantum"]]
    best, ours = min(classical, key=lambda r: abs(r["error"])), min(quantum, key=lambda r: abs(r["error"]))
    return {"id": id, "title": title, "quantity": quantity, "unit": "kJ/mol", **out, "best_classical": best["method"], "best_quantum": ours["method"],
            "quantum_is_closer": abs(ours["error"]) + ours["standard_error"] < abs(best["error"]), "seconds": time.perf_counter() - began}


# ------------------------------------------------------------------ the lesson
def drug_discovery_lesson(*, shots: int = 200_000, seed: int = 0) -> dict[str, Any]:
    """From a molecule to a binding strength in five steps, each checked against a published or exact number.

    1 mean field and correlation of water against published energies, 2 the same molecule on a quantum computer, 3 the noise of
    measuring it, 4 the hydrogen bond between two molecules, 5 what an energy error means for the strength of a drug.
    """
    steps, book = [], _data()["water_benchmark"]
    water = Molecule(("O", "H", "H"), tuple(tuple(x * BOHR for x in r) for r in book["places_bohr"]), name="water")

    def step(title, value, reference, tolerance, source, lesson, **more):
        steps.append({"step": len(steps) + 1, "title": title, "value": value, "reference": reference, "error": value - reference, "tolerance": tolerance, "passed": bool(abs(value - reference) <= tolerance), "source": source,
                      "lesson": lesson, **more})
    hf = energy(water, "HF", "STO-3G", tolerance=1e-10)["energy"]
    step("Mean field of water", hf, book["HF"], 1e-6, book["source"], "Every electron moves in the average field of the others. This misses about 0.07 hartree here.")
    full = {m: energy(water, m, "STO-3G", freeze_core=False)["energy"] - hf for m in ("MP2", "CCSD")}
    for m, v in full.items():
        step(f"Correlation of water with {m}", v, book[m], 1e-6, book["source"], "Correlation is what the mean field misses. CCSD is much closer to exact than MP2.")
    p = qubit_problem(water)
    run = cluster_energy(p)
    step("Water on 12 simulated qubits", run["energy"], p["active_space_energy"], 0.0016, "exact diagonalisation of the same orbitals", "The circuit is trained until the energy stops falling. 0.0016 hartree is 1 kcal/mol, called chemical accuracy.",
         parameters=run["parameters"], cnots=run["cnots"])
    state = run["ansatz"].qubit_state(run["ansatz"].state(run["theta"]))
    noise = sampled_energy(p["qubit_hamiltonian"], state / np.linalg.norm(state), shots, seed=seed)
    step("The same energy from measurements", noise["energy"], run["energy"], 4 * noise["error"], "the state vector of the circuit", "Ten times less error needs a hundred times more shots.", standard_error=noise["error"], shots=noise["shots"],
         shots_for_chemical_accuracy=math.ceil(noise["shots"] * (noise["error"] / 0.0016) ** 2))
    pair, one = molecule("water dimer"), molecule("H2O")
    binding = {b: energy(pair, "MP2", b)["energy"] - 2 * energy(one, "MP2", b)["energy"] for b in ("6-31G", "6-31G*")}
    spread = abs(binding["6-31G"] - binding["6-31G*"])
    strength = combine_errors({"binding": (binding["6-31G*"], spread), "measurement": (0.0, noise["error"])}, {"binding": 1, "measurement": 1})
    exact = energy(pair, "CCSD(T)", "6-31G*")["energy"] - 2 * energy(one, "CCSD(T)", "6-31G*")["energy"]
    step("A hydrogen bond with its uncertainty", strength["value"] * KCAL, exact * KCAL, strength["error"] * KCAL, "CCSD(T) in the same basis set; the uncertainty is the change between two basis sets",
         "Report a range, not one number. Here the choice of basis set matters more than the shots.", standard_error=strength["error"] * KCAL)
    k = rate(0.0, 1 / KCAL, level=0.6826894921370859)
    step("What an error of 1 kcal/mol does to a binding constant", k["factor"], math.exp(1 / KCAL / (3.166811563e-6 * 298.15)), 1e-6, "Boltzmann factor at 298 K", "The binding constant depends exponentially on the energy: 1 kcal/mol is a factor of about five.")
    return {"steps": steps, "passed": all(x["passed"] for x in steps), "constraints": ["teaching example with water; it does not predict the effect of any drug", IDEAL, "solvent, entropy and the protein are missing"]}


__all__ = ["CASES", "chemistry_case", "drug_discovery_lesson", "molecule"]
