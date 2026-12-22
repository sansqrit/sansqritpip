"""Formal-ish cross-check helpers against known simulators.

These helpers are optional and run only when the target SDK is installed. They
are intended for CI/regression testing, not mathematical proof certificates.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isclose

from .circuit import Circuit
from .errors import QuantumError
from .interop import to_cirq, to_qiskit


@dataclass(frozen=True)
class VerificationResult:
    backend: str
    passed: bool
    max_delta: float
    details: str


def compare_probabilities(a: dict[str, float], b: dict[str, float], *, atol: float = 1e-8) -> VerificationResult:
    keys = set(a) | set(b)
    max_delta = max((abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys), default=0.0)
    return VerificationResult("probabilities", max_delta <= atol, max_delta, f"{len(keys)} basis states compared")


def verify_with_qiskit(circuit: Circuit, *, atol: float = 1e-8) -> VerificationResult:
    try:
        from qiskit.quantum_info import Statevector
    except Exception as exc:
        raise QuantumError("Qiskit verification requires qiskit. Install with: pip install sansqrit[qiskit]") from exc
    sans = circuit.run(backend="sparse").probabilities()
    qc = to_qiskit(circuit)
    sv = Statevector.from_instruction(qc)
    probs = sv.probabilities_dict()
    result = compare_probabilities(sans, {k: float(v) for k, v in probs.items()}, atol=atol)
    return VerificationResult("qiskit", result.passed, result.max_delta, result.details)


def verify_with_cirq(circuit: Circuit, *, atol: float = 1e-8) -> VerificationResult:
    try:
        import cirq
    except Exception as exc:
        raise QuantumError("Cirq verification requires cirq. Install with: pip install sansqrit[cirq]") from exc
    sans = circuit.run(backend="sparse").probabilities()
    cc = to_cirq(circuit)
    result = cirq.Simulator(dtype=complex).simulate(cc, qubit_order=cirq.LineQubit.range(circuit.n_qubits))
    # Cirq puts qubit 0 first; Sansqrit bitstrings put it last.
    probs = {format(i, f"0{circuit.n_qubits}b")[::-1]: abs(complex(amp)) ** 2 for i, amp in enumerate(result.final_state_vector)}
    res = compare_probabilities(sans, probs, atol=atol)
    return VerificationResult("cirq", res.passed, res.max_delta, res.details)


def verify_with_braket(circuit: Circuit, *, shots: int = 0, atol: float = 1e-8) -> VerificationResult:
    """Compare with Braket's local simulator: exact probabilities, or sampled within 5 sigma when ``shots`` > 0.

    If the SDK is missing or cannot represent the circuit the result is ``passed=False`` with the reason.
    """
    try:
        from .sdk_a21 import run_braket_local
        sans = circuit.run(backend="sparse").probabilities()
        r = run_braket_local(circuit, shots=shots)
        if not shots:
            res = compare_probabilities(sans, r["probabilities"], atol=atol)
            return VerificationResult("braket", res.passed, res.max_delta, res.details)
        res = compare_probabilities(sans, {k: v / shots for k, v in r["counts"].items()}, atol=max(atol, 2.5 / shots ** 0.5))
        return VerificationResult("braket", res.passed, res.max_delta, f"LocalSimulator sampled comparison, {shots} shots")
    except Exception as exc:
        return VerificationResult("braket", False, float("nan"), str(exc))


def verify_with_stim(circuit: Circuit, *, atol: float = 1e-6) -> VerificationResult:
    """Compare a Clifford circuit's exact probabilities with Stim's tableau simulator (up to 12 qubits)."""
    try:
        from .sdk_a21 import to_stim
        sc = to_stim(circuit)
        import stim
        n = circuit.n_qubits
        if n > 12:
            return VerificationResult("stim", False, float("nan"), "state comparison is limited to 12 qubits")
        sim = stim.TableauSimulator()
        sim.set_num_qubits(n)
        sim.do(sc)
        psi = sim.state_vector(endian="little")
        probs = {format(i, f"0{n}b"): abs(complex(a)) ** 2 for i, a in enumerate(psi)}
        res = compare_probabilities(circuit.run(backend="sparse").probabilities(), probs, atol=max(atol, 1e-6))
        return VerificationResult("stim", res.passed, res.max_delta, res.details)
    except Exception as exc:
        return VerificationResult("stim", False, float("nan"), str(exc))


def conformance_report(circuit: Circuit, *, atol: float = 1e-8) -> dict:
    """Run all available cross-framework checks and return a JSON-safe report."""
    checks = [verify_with_qiskit, verify_with_cirq]
    results = []
    for fn in checks:
        try:
            r = fn(circuit, atol=atol)
        except Exception as exc:
            r = VerificationResult(fn.__name__.replace("verify_with_", ""), False, float("nan"), str(exc))
        results.append(r.__dict__)
    results.append(verify_with_braket(circuit, atol=atol).__dict__)
    results.append(verify_with_stim(circuit).__dict__)
    return {"n_qubits": circuit.n_qubits, "operations": len(circuit.operations), "results": results}

def verify_all_available(circuit: Circuit, *, atol: float = 1e-8) -> list[VerificationResult]:
    out: list[VerificationResult] = []
    for fn in (verify_with_qiskit, verify_with_cirq):
        try:
            out.append(fn(circuit, atol=atol))
        except Exception as exc:
            out.append(VerificationResult(fn.__name__.replace("verify_with_", ""), False, float("nan"), str(exc)))
    out.append(verify_with_braket(circuit, atol=atol))
    out.append(verify_with_stim(circuit))
    return out
