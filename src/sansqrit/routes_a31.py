"""Which engine each algorithm of the library really uses, checked against known answers.

    for row in algorithm_routes():
        print(row["name"], row["right"], row["engines"], row["label"])

Every example runs once with the core in the mode "check", where each vector is calculated in both ways and compared, and once with the
plain loop of the earlier versions. Functions of version 0.3 that do not simulate a circuit are listed with their label and start no engine.
"""
from __future__ import annotations

import warnings
from typing import Any, Callable

import numpy as np

from .core_a31 import core_mode, stats
from .errors import ValidationError
from .planner_a31 import trace


def _examples() -> dict[str, tuple[Callable[[], Any], Callable[[Any], bool]]]:
    from . import algorithms as old
    from . import algorithms_a22 as a
    from . import quantum as q
    from .engine import QuantumEngine
    from .quantum import textbook as t
    near = lambda x, y, d: bool(np.all(np.abs(np.asarray(x) - np.asarray(y)) <= d))  # noqa: E731
    turn = np.diag([1, np.exp(2j * np.pi * 5 / 16)])
    h2 = q.h2_hamiltonian_sto3g()
    ground = float(np.linalg.eigvalsh(h2.to_matrix())[0])
    square = [(0, 1), (1, 2), (2, 3), (3, 0)]
    x, y = np.array([.1, .2]), np.array([.3, .4])

    def flat(e):  # the transform of basis state 0
        old.qft(e)
        return e
    one, two = QuantumEngine.create(1), QuantumEngine.create(1)
    two.H(0)
    out: dict[str, tuple[Callable[[], Any], Callable[[Any], bool]]] = {
        "quantum.textbook.grover_search": (lambda: t.grover_search(4, 5, shots=200, seed=1), lambda r: r.answer == 5 and near(r.success_probability, np.sin(7 * np.arcsin(.25)) ** 2, 1e-9)),
        "quantum.textbook.bernstein_vazirani": (lambda: t.bernstein_vazirani("1011", seed=1), lambda r: r.answer == "1011" and set(r.counts) == {"1011"}),
        "quantum.textbook.deutsch_jozsa": (lambda: (t.deutsch_jozsa(3, "balanced", seed=1), t.deutsch_jozsa(3, "constant", seed=1)), lambda r: (r[0].answer, r[1].answer) == ("balanced", "constant")),
        "quantum.textbook.simon": (lambda: t.simon("110", seed=1), lambda r: r.answer == "110"),
        "quantum.textbook.phase_estimation": (lambda: t.phase_estimation(turn, [0, 1], 5, seed=1), lambda r: r.answer == 5 / 16),
        "quantum.textbook.iterative_phase_estimation": (lambda: t.iterative_phase_estimation(turn, [0, 1], 5, seed=1), lambda r: r.answer == 5 / 16),
        "quantum.textbook.quantum_counting": (lambda: t.quantum_counting(3, [1, 6], seed=1), lambda r: r.answer == 2),
        "quantum.textbook.swap_test": (lambda: t.swap_test([1, 0], [1, 1], seed=1), lambda r: near(r.answer, .5, .06)),
        "quantum.textbook.hadamard_test": (lambda: t.hadamard_test(turn, [0, 1], seed=1), lambda r: near(r.answer, np.cos(np.pi * 5 / 8), .06)),
        "quantum.textbook.teleport_state": (lambda: t.teleport_state([.6, .8], seed=1), lambda r: r.answer == 1),
        "quantum.textbook.superdense_coding": (lambda: t.superdense_coding(1, 0, seed=1), lambda r: r.answer == (1, 0)),
        "quantum.variational.vqe": (lambda: q.vqe(h2), lambda r: near(r.energy, ground, 1e-6)),
        "quantum.variational.qaoa_maxcut": (lambda: q.qaoa_maxcut(4, square, seed=1), lambda r: r.best_bitstring in {"0101", "1010"} and near(r.best_cost, -4, 1e-9)),
        "quantum.variational.quantum_kernel_matrix": (lambda: q.quantum_kernel_matrix([x, y]), lambda r: near(np.diag(r), 1, 1e-9) and near(r, r.T, 1e-9) and near(r[0, 1], abs(np.vdot(*(q.zz_feature_map(2)(list(v)).statevector() for v in (x, y)))) ** 2, 1e-9)),
        "algorithms_a22.solve_linear_qsvt": (lambda: a.solve_linear_qsvt(np.array([[1, .2], [.2, .8]]), [1, 0], condition=2), lambda r: near(r["solution"], np.linalg.solve([[1, .2], [.2, .8]], [1, 0]), .01)),
        "algorithms_a22.simulate_hamiltonian": (lambda: a.simulate_hamiltonian(h2, .5, 12), lambda r: near(r["block"], r["reference"], 1e-6)),
        "algorithms_a22.iterative_amplitude": (lambda: a.iterative_amplitude(a.expectation_problem([.5, .5], [.2, .8])), lambda r: near(r["estimate"], .5, .03)),
        "algorithms_a22.count_marked": (lambda: a.count_marked(3, [1, 6]), lambda r: r["interval"][0] - .02 <= .25 <= r["interval"][1] + .02),
        "algorithms_a22.continuous_walk": (lambda: a.continuous_walk([[0, 1], [1, 0]], .5), lambda r: near(r["probabilities"], [np.cos(.5) ** 2, np.sin(.5) ** 2], 1e-9)),
        "algorithms_a22.coined_walk": (lambda: a.coined_walk(3, 3), lambda r: near(r["probabilities"], r["reference"], 1e-9) and near(sum(r["probabilities"]), 1, 1e-9)),
        "algorithms.qft": (lambda: flat(QuantumEngine.create(3)), lambda e: near(list(e.amplitudes().values()), 8 ** -.5, 1e-12) and len(e.amplitudes()) == 8),
        "algorithms.iqft": (lambda: old.iqft(flat(QuantumEngine.create(3))), lambda e: near(e.amplitudes().get(0, 0), 1, 1e-9)),
        "algorithms.grover_search": (lambda: old.grover_search(4, 5, seed=1), lambda r: max(r.counts, key=r.counts.get) in {5, "0101"}),
        "algorithms.grover_search_multi": (lambda: old.grover_search_multi(4, [5], seed=1), lambda r: max(r.counts, key=r.counts.get) in {5, "0101"}),
        "algorithms.deutsch_jozsa": (lambda: old.deutsch_jozsa(3, "balanced", seed=1), lambda r: r == "balanced"),
        "algorithms.bernstein_vazirani": (lambda: old.bernstein_vazirani("1011", seed=1), lambda r: "".join(map(str, r)) == "1011"),
        "algorithms.simon_algorithm": (lambda: old.simon_algorithm("110"), lambda r: "".join(map(str, r)) == "110"),
        "algorithms.quantum_phase_estimation": (lambda: [old.quantum_phase_estimation(k / 16, 4, seed=1) for k in range(16)], lambda r: near([x.phase for x in r], np.arange(16) / 16, 1e-12) and all(len(x.counts) == 1 for x in r)),
        "algorithms.qaoa_maxcut": (lambda: old.qaoa_maxcut(4, square, seed=1), lambda r: r.best_value == 4),
        "algorithms.teleport": (lambda: old.teleport(1, seed=1), lambda r: all(k[0] == "1" for k in r[2])),
        "algorithms.superdense_coding": (lambda: [old.superdense_coding(b, c, seed=1) for b in (0, 1) for c in (0, 1)], lambda r: r == [(0, 0), (0, 1), (1, 0), (1, 1)]),
        "algorithms.swap_test": (lambda: old.swap_test(one, two), lambda r: near(r if isinstance(r, float) else r[0], .5, .06)),
        "algorithms.bb84_qkd": (lambda: old.bb84_qkd(32, seed=1), lambda r: r[0] == r[1] and r[2] == 0),
        "algorithms.variational_classifier": (lambda: old.variational_classifier([.1, .2]), lambda r: np.isfinite(r).all()),
        "algorithms.vqe_h2": (lambda: old.vqe_h2(seed=1), lambda r: np.isfinite(r.energy)),
        "algorithms.amplitude_estimation": (lambda: old.amplitude_estimation(.5, 4), lambda r: near(r, .5, .1)),
        "algorithms.quantum_counting": (lambda: old.quantum_counting(3, 2, 6), lambda r: near(r, 2, .5)),
        "algorithms.hhl_solve": (lambda: old.hhl_solve([[1, 0], [0, 2]], [1, 2]), lambda r: near(r.solution, [1, 1], 1e-9)),
        "algorithms.shor_factor": (lambda: old.shor_factor(15), lambda r: sorted(r) == [3, 5]),
    }
    return out


def _label(name: str) -> str:
    from .algorithms import ALGORITHM_MATURITY
    place, _, short = name.rpartition(".")
    return ALGORITHM_MATURITY[short]["maturity"] if place == "algorithms" else "circuit"


def algorithm_routes(names: Any = None) -> list[dict[str, Any]]:
    """One row per algorithm: engines that were started, largest width, answer right or not in both ways, vectors that were compared, label.

    ``label_right`` says whether the label agrees with what was seen: "circuit" and "educational" must start an engine, the others must not.
    """
    examples, rows = _examples(), []
    if names is not None:
        names = [names] if isinstance(names, str) else list(names)
        if set(names) - set(examples):
            raise ValidationError(f"no example for {sorted(set(names) - set(examples))}")
        examples = {k: v for k, v in examples.items() if k in names}
    for name, (run, right) in examples.items():
        before = stats["checked"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with trace() as seen, core_mode("check"):
                new = run()
            compared = stats["checked"] - before
            with core_mode("reference"):
                old = run()
        label = _label(name)
        rows.append({"name": "sansqrit." + name, "engines": sorted({e for e, _ in seen}), "starts": len(seen), "qubits": max((n for _, n in seen), default=0), "vectors_compared": compared,
                     "right": bool(right(new)), "right_with_reference": bool(right(old)), "label": label, "label_right": bool(seen) == (label in {"circuit", "educational"})})
    return rows


__all__ = ["algorithm_routes"]
