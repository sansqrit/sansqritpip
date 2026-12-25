"""NVIDIA CUDA-Q kernels, Azure Quantum submission and resource estimates (CMP-126, V2-153, V2-152, GL-109).

    source = cudaq_source(circuit, "cpp")                    # or "python"
    run_cudaq(circuit, shots=1000, seed=1)["counts"]         # CUDA-Q installed (Linux); target "qpp-cpu"
    submit_azure(circuit, workspace.get_targets("ionq.simulator"), shots=100)     # your own Azure workspace
    estimate_resources(circuit)                               # Microsoft's estimator, on this computer, no account

``circuit`` is a :class:`sansqrit.circuit.Circuit`. Counts use Sansqrit's order: qubit 0 is the rightmost bit.
"""
from __future__ import annotations

import importlib.util
import math
import sys
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .circuit import Circuit
from .errors import ExecutionModeError, FeatureNotAvailableError, ResourceLimitExceeded, ValidationError

__all__ = ["cudaq_source", "estimate_resources", "ionq_input", "run_cudaq", "submit_azure"]

_HALF = math.pi / 2


def _primitives(circuit: Circuit):
    """(gate, controls, targets, angles) with gates that CUDA-Q has, exactly (no global phase is dropped)."""
    if not isinstance(circuit, Circuit) or not 1 <= circuit.n_qubits <= 64 or len(circuit.operations) > 100_000:
        raise ValidationError("give a sansqrit Circuit of 1 to 64 qubits and at most 100,000 gates")

    def rzz(a, b, t):
        return [("x", [a], [b], []), ("rz", [], [b], [t]), ("x", [a], [b], [])]

    for op in circuit.operations:
        q, p = list(op.qubits), [float(x) for x in op.params]
        if any(not math.isfinite(x) for x in p):
            raise ValidationError("angles must be finite numbers")
        name = op.name
        if name in ("H", "X", "Y", "Z", "S", "T"):
            yield name.lower(), [], q, []
        elif name in ("Sdg", "Tdg"):
            yield name[0].lower() + ".adj", [], q, []
        elif name in ("Rx", "Ry", "Rz"):
            yield name.lower(), [], q, p
        elif name in ("Phase", "U1"):
            yield "r1", [], q, p
        elif name == "U3":
            yield "u3", [], q, p
        elif name == "U2":
            yield "u3", [], q, [_HALF, *p]
        elif name == "SX":  # H S H is SX itself, not only up to a phase
            yield from [("h", [], q, []), ("s", [], q, []), ("h", [], q, [])]
        elif name == "SXdg":
            yield from [("h", [], q, []), ("s.adj", [], q, []), ("h", [], q, [])]
        elif name == "I":
            continue
        elif name in ("CNOT", "CY", "CZ", "CH"):
            yield {"CNOT": "x", "CY": "y", "CZ": "z", "CH": "h"}[name], q[:1], q[1:], []
        elif name in ("CRx", "CRy", "CRz"):
            yield name[1:].lower(), q[:1], q[1:], p
        elif name == "CP":
            yield "r1", q[:1], q[1:], p
        elif name == "Toffoli":
            yield "x", q[:2], q[2:], []
        elif name == "CCZ":
            yield "z", q[:2], q[2:], []
        elif name == "SWAP":
            yield "swap", [], q, []
        elif name == "Fredkin":
            yield "swap", q[:1], q[1:], []
        elif name == "RZZ":
            yield from rzz(q[0], q[1], p[0])
        elif name == "RXX":
            yield from [("h", [], [x], []) for x in q] + rzz(q[0], q[1], p[0]) + [("h", [], [x], []) for x in q]
        elif name == "RYY":
            yield from [("rx", [], [x], [_HALF]) for x in q] + rzz(q[0], q[1], p[0]) + [("rx", [], [x], [-_HALF]) for x in q]
        else:
            raise FeatureNotAvailableError(f"no CUDA-Q translation for the gate {name}")


def cudaq_source(circuit: Circuit, language: str = "python", *, measure: bool = True) -> str:
    """Source of one CUDA-Q kernel, with a ``main`` that samples it."""
    n = None
    lines = []
    for gate, controls, targets, angles in _primitives(circuit):
        base, _, adjoint = gate.partition(".")
        values = [repr(a) for a in angles]
        wires = [f"q[{w}]" for w in (*controls, *targets)]
        if language == "python":
            call = base + (".adj" if adjoint else ".ctrl" if controls else "")
            lines.append(f"    {call}({', '.join(values + wires)})")
        elif language == "cpp":
            kind = "<cudaq::adj>" if adjoint else "<cudaq::ctrl>" if controls else ""
            lines.append(f"    {base}{kind}({', '.join(values + wires)});")
        else:
            raise ValidationError("the language is 'python' or 'cpp'")
    n = circuit.n_qubits
    if language == "python":
        body = "\n".join(lines + (["    mz(q)"] if measure else [])) or "    pass"
        return (f"import cudaq\n\n\n@cudaq.kernel\ndef circuit():\n    q = cudaq.qvector({n})\n{body}\n\n\n"
                "if __name__ == \"__main__\":\n    print(cudaq.sample(circuit, shots_count=1000))\n")
    if language != "cpp":
        raise ValidationError("the language is 'python' or 'cpp'")
    body = "\n".join(lines + (["    mz(q);"] if measure else []))
    return (f"#include <cudaq.h>\n\nstruct circuit {{\n  void operator()() __qpu__ {{\n    cudaq::qvector q({n});\n{body}\n  }}\n}};\n\n"
            "int main() {\n  auto counts = cudaq::sample(1000, circuit{});\n  for (auto &[bits, count] : counts)\n"
            "    printf(\"%s %zu\\n\", bits.c_str(), count);\n  return 0;\n}\n")


def run_cudaq(circuit: Circuit, *, shots: int | None = None, target: str = "qpp-cpu", seed: int | None = None) -> dict[str, Any]:
    """With ``shots``, counts; without, all amplitudes. Limits are checked before CUDA-Q is touched."""
    if target not in ("qpp-cpu", "nvidia"):
        raise ExecutionModeError("the targets are qpp-cpu and nvidia")
    if circuit.n_qubits > (20 if shots is None else 28):
        raise ResourceLimitExceeded("at most 20 qubits for amplitudes and 28 for sampling")
    if shots is not None and not 1 <= shots <= 10_000_000:
        raise ValidationError("shots is 1 to 10,000,000")
    source = cudaq_source(circuit, "python", measure=shots is not None)
    try:
        import cudaq
    except ImportError:
        raise FeatureNotAvailableError("running a kernel needs CUDA-Q (package cudaq, Linux)") from None
    if target == "nvidia" and not (cudaq.num_available_gpus() > 0 and cudaq.has_target("nvidia")):
        raise ExecutionModeError("the nvidia target needs an NVIDIA GPU; none is available")
    cudaq.set_target(target)
    if seed is not None:
        cudaq.set_random_seed(seed)
    n = circuit.n_qubits
    with _kernel_module(source) as module:
        if shots is None:
            state = cudaq.get_state(module.circuit)
            return {"target": target, "amplitudes": [complex(state.amplitude([(i >> q) & 1 for q in range(n)])) for i in range(1 << n)]}
        counts = cudaq.sample(module.circuit, shots_count=shots)
        return {"target": target, "shots": shots, "counts": {bits[::-1]: count for bits, count in counts.items()}}


@contextmanager
def _kernel_module(source: str):
    """The generated text as a real module file: CUDA-Q reads a kernel's source back from its file."""
    with tempfile.TemporaryDirectory(prefix="sansqrit-cudaq-") as folder:
        path = Path(folder) / f"sansqrit_kernel_{uuid.uuid4().hex}.py"
        path.write_text(source, encoding="utf-8")  # our own text: gate names and numbers
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[path.stem] = module
        try:
            spec.loader.exec_module(module)
            yield module
        finally:
            del sys.modules[path.stem]


# ---------------------------------------------------------------- Azure Quantum
_IONQ = {"H": "h", "X": "x", "Y": "y", "Z": "z", "S": "s", "Sdg": "si", "T": "t", "Tdg": "ti", "SX": "v", "SXdg": "vi",
         "Rx": "rx", "Ry": "ry", "Rz": "rz"}


def ionq_input(circuit: Circuit) -> dict[str, Any]:
    """The circuit in IonQ's ``ionq.circuit.v1`` form."""
    gates = []
    for op in circuit.operations:
        q = list(op.qubits)
        if op.name in _IONQ:
            gates.append({"gate": _IONQ[op.name], "target": q[0], **({"rotation": float(op.params[0])} if op.params else {})})
        elif op.name == "CNOT":
            gates.append({"gate": "cnot", "control": q[0], "target": q[1]})
        elif op.name == "Toffoli":
            gates.append({"gate": "cnot", "controls": q[:2], "target": q[2]})
        elif op.name == "SWAP":
            gates.append({"gate": "swap", "targets": q})
        elif op.name in ("RXX", "RYY", "RZZ"):
            gates.append({"gate": op.name[1:].lower(), "targets": q, "rotation": float(op.params[0])})
        elif op.name != "I":
            raise FeatureNotAvailableError(f"IonQ's circuit form has no gate {op.name}; rewrite the circuit first")
    return {"qubits": circuit.n_qubits, "circuit": gates}


def submit_azure(circuit: Circuit, target: Any, *, shots: int = 100, name: str = "sansqrit", wait_seconds: float = 300.0) -> dict[str, Any]:
    """Send to a target of your Azure Quantum workspace (IonQ or Quantinuum families) and wait for the counts.

    This may cost money on a hardware target. Sansqrit holds no credentials; the workspace object is yours.
    """
    if not 1 <= shots <= 100_000 or not isinstance(circuit, Circuit):
        raise ValidationError("give a Circuit and 1 to 100,000 shots")
    provider = str(getattr(target, "provider_id", "") or str(getattr(target, "name", "")).split(".")[0]).lower()
    if provider == "ionq":
        data, form, output = ionq_input(circuit), "ionq.circuit.v1", "ionq.quantum-results.v1"
    elif provider == "quantinuum":
        data, form, output = circuit.qasm2(include_measure=True), "honeywell.openqasm.v1", "honeywell.quantum-results.v1"
    else:
        raise FeatureNotAvailableError("submission is written for IonQ and Quantinuum targets")
    job = target.submit(input_data=data, name=name, shots=shots, input_data_format=form, output_data_format=output)
    job.wait_until_completed(timeout_secs=wait_seconds)
    status = getattr(job.details, "status", None)
    if status != "Succeeded":
        raise ExecutionModeError(f"the Azure job ended as {status}")
    raw = job.get_results()
    n = circuit.n_qubits
    if provider == "ionq":  # {"histogram": {"<integer, qubit 0 lowest>": probability}}
        counts = {format(int(k), f"0{n}b"): round(float(v) * shots) for k, v in raw["histogram"].items()}
    else:  # {"c": ["<bit of the highest classical register index first>", ...]} one entry per shot
        counts = {}
        for bits in next(iter(raw.values())):
            counts[bits] = counts.get(bits, 0) + 1
    return {"job": job.id, "target": getattr(target, "name", provider), "shots": shots, "counts": counts}


# ---------------------------------------------------------------- resource estimates
def estimate_resources(circuit: Circuit, *, error_budget: float = 0.001,
                       hardware: tuple[str, ...] = ("qubit_gate_ns_e3", "qubit_gate_ns_e4", "qubit_maj_ns_e6")) -> dict[str, Any]:
    """Logical counts and the physical qubits and time under several assumed hardware types.

    The figures come from Microsoft's resource estimator (package ``qdk``), run locally. They rest on its error-correction
    and hardware models; the spread between hardware types shows how much the answer depends on the assumptions.
    """
    if not 0 < error_budget < 1 or not hardware or not isinstance(circuit, Circuit) or not circuit.operations:
        raise ValidationError("give a non-empty Circuit, an error budget between 0 and 1 and at least one hardware type")
    try:
        try:
            from qdk import openqasm
        except ImportError:
            from qsharp import openqasm
    except ImportError:
        raise FeatureNotAvailableError("estimates need the package qdk (or qsharp)") from None
    program = circuit.qasm3(include_measure=True)
    rows, counts = [], None
    for name in hardware:
        params: dict[str, Any] = {"errorBudget": error_budget, "qubitParams": {"name": name}}
        if "maj" in name:
            params["qecScheme"] = {"name": "floquet_code"}
        try:
            data = openqasm.estimate(program, params=params).data()
        except Exception as e:  # the estimator has its own error types
            raise ValidationError(f"the estimator refused the circuit: {e}") from None
        counts = data["logicalCounts"]
        physical = data["physicalCounts"]
        rows.append({"hardware": name, "physical_qubits": physical["physicalQubits"], "runtime_ns": physical["runtime"],
                     "code_distance": data["logicalQubit"]["codeDistance"], "error_budget": error_budget})
    spread = {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in ("physical_qubits", "runtime_ns")}
    return {"logical": counts, "physical": rows, "range": spread,
            "assumptions": "surface code for gate-based qubits, floquet code for Majorana qubits, estimator defaults otherwise"}
