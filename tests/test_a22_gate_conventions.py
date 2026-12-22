"""Every named gate gives the same physics in every engine: V2 typed IR, the 0.3 DSL engines and the QASM exporters."""
import numpy as np
import pytest

from sansqrit import Circuit
from sansqrit.engine import QuantumEngine
from sansqrit.errors import QuantumError
from sansqrit.quantum import CircuitIR
from sansqrit.quantum.circuit_ir import INSTRUCTION_SET

LEGACY = sorted(set(INSTRUCTION_SET))
CLIFFORD = {"I", "X", "Y", "Z", "H", "S", "Sdg", "SX", "SXdg", "CNOT", "CZ", "CY", "SWAP", "iSWAP", "DCX", "ECR", "MS"}
WIRES = {1: [1], 2: [2, 0], 3: [2, 0, 1], 4: [2, 0, 3, 1]}
VALUES = (0.37, 1.1, -0.6)


def _spec(name):
    n, p = INSTRUCTION_SET[name]
    return WIRES[n or 4], VALUES[:p]


def _layers():
    rng = np.random.default_rng(17)
    return [[(tuple(rng.uniform(0, 6, 3)), q) for q in range(4)] for _ in range(2)]


def _expected(name, layers):
    wires, params = _spec(name)
    c = CircuitIR(4)
    for angles, q in layers[0]:
        c.append("U3", [q], angles)
    c.append(name, wires, params)
    for angles, q in layers[1]:
        c.append("U3", [q], angles)
    return np.abs(c.statevector()) ** 2


def _vector(probabilities):
    out = np.zeros(16)
    for bits, p in probabilities.items():
        out[int(bits, 2)] += p
    return out


@pytest.mark.parametrize("backend", ["sparse", "threaded", "sharded", "mps", "hierarchical", "density"])
@pytest.mark.parametrize("lookup", [True, False])
def test_gates_agree_across_engines(backend, lookup):
    layers, wrong = _layers(), []
    for name in LEGACY:
        wires, params = _spec(name)
        engine = QuantumEngine.create(4, backend=backend, use_lookup=lookup, seed=1)
        for angles, q in layers[0]:
            engine.apply("U3", q, params=angles)
        if backend in {"mps", "density"} and len(wires) > 2:
            with pytest.raises(QuantumError):  # these engines refuse wide gates instead of approximating them
                engine.apply(name, *wires, params=params)
            continue
        engine.apply(name, *wires, params=params)
        for angles, q in layers[1]:
            engine.apply("U3", q, params=angles)
        if not np.allclose(_vector(engine.probabilities()), _expected(name, layers), atol=1e-7):
            wrong.append(name)
    assert not wrong


@pytest.mark.parametrize("name", sorted(CLIFFORD))
def test_stabilizer_engine_agrees(name):
    wires, params = _spec(name)
    for seed in range(4):
        rng = np.random.default_rng(seed)
        engine, c = QuantumEngine.create(4, backend="stabilizer", seed=1), CircuitIR(4)

        def scramble():
            for _ in range(10):
                g = str(rng.choice(["H", "S", "CNOT"]))
                q = [int(x) for x in rng.choice(4, 2 if g == "CNOT" else 1, replace=False)]
                engine.apply(g, *q)
                c.append(g, q)
        scramble()
        engine.apply(name, *wires)
        assert engine.history[-1].name == name
        c.append(name, wires)
        scramble()
        counts = engine.measure_all(shots=400)
        p = np.abs(c.statevector()) ** 2
        assert all(p[int(bits, 2)] > 1e-9 for bits in counts)


@pytest.mark.parametrize("name", LEGACY)
def test_legacy_exports_keep_the_gate(name):
    from sansqrit.quantum.qasm_io import parse_qasm
    wires, params = _spec(name)
    try:
        text = Circuit(4).add(name, *wires, params=params).qasm3()
    except Exception as exc:
        assert getattr(exc, "code", "") == "SQ-232" and name in {"CU", "iSWAP", "SqrtSWAP", "fSWAP", "ECR"}
        return
    got = parse_qasm(text).unitary_matrix()
    want = CircuitIR(4).append(name, wires, params).unitary_matrix()
    assert abs(np.trace(got.conj().T @ want)) / 16 == pytest.approx(1, abs=1e-9)


def test_release_closures_and_guide_examples():
    import pathlib
    import re
    import sansqrit as sq
    from sansqrit import catalog
    from sansqrit.catalog.status_a22 import CHANGES
    assert sq.__version__ == "2.0.0a22" and len(CHANGES) == 76
    for row, (status, apis, note) in CHANGES.items():
        assert catalog.get(row)["status"] == status == "available" and apis and note
    guide = pathlib.Path(sq.__file__).parent / "docs" / "V2_A22_ARCHITECTURE.md"
    blocks = re.findall(r"```python\n(.*?)```", guide.read_text(encoding="utf-8"), re.S)
    assert len(blocks) == 4
    for source in blocks:
        exec(compile(source, "guide", "exec"), {})
