"""One capability contract for every backend, checked before any state is allocated.

``check_legacy`` guards ``Circuit.run``; ``check_backend`` covers both the 0.3 engines and the typed
emulator; ``support_matrix`` lists what each backend would accept for a given circuit.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib.util import find_spec
from typing import Any, Iterable, Mapping

from .errors import FeatureNotAvailableError, QuantumError, ResourceLimitExceeded, ValidationError
from .gates import MULTI_GATES, SINGLE_GATES, THREE_GATES, TWO_GATES, canonical_gate_name

_CANON = lambda names: frozenset(canonical_gate_name(g) for g in names)
_ALL = _CANON(SINGLE_GATES | TWO_GATES | THREE_GATES | MULTI_GATES)
_LOCAL = _CANON(SINGLE_GATES | TWO_GATES)
_CLIFFORD = frozenset({"I", "X", "Y", "Z", "H", "S", "Sdg", "CNOT", "CZ", "SWAP", "SX", "SXdg", "CY", "DCX", "iSWAP", "ECR", "MS"})


@dataclass(frozen=True)
class LegacyCapability:
    backend: str
    aliases: tuple[str, ...]
    gates: frozenset[str]
    exact: bool
    max_qubits: int | None = None
    requires: str | None = None

    def manifest(self) -> dict[str, Any]:
        return {**asdict(self), "gates": sorted(self.gates), "aliases": list(self.aliases)}


LEGACY = [
    LegacyCapability("sparse", (), _ALL, True),
    LegacyCapability("sharded", (), _ALL, True),
    LegacyCapability("threaded", (), _ALL, True),
    LegacyCapability("stabilizer", ("clifford",), _CLIFFORD, True),
    LegacyCapability("mps", ("tensor", "tensor-network"), _LOCAL, False),
    LegacyCapability("density", ("density-matrix", "noisy"), _LOCAL, True),
    LegacyCapability("hierarchical", ("hierarchical-tensor", "tensor-shards", "block-tensor"), _ALL, True),
    LegacyCapability("gpu", ("cupy", "cuda"), _LOCAL, True, 32, "cupy"),
    LegacyCapability("distributed", ("cluster",), _ALL, True),
]
_BY_NAME = {n: c for c in LEGACY for n in (c.backend, *c.aliases)}


def legacy_manifest() -> list[dict[str, Any]]:
    return [c.manifest() for c in LEGACY]


def check_legacy(n_qubits: int, operations: Iterable[Any], backend: str, *, shots: int | None = None,
                 options: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate a complete legacy gate list against one backend, or raise before running any of it."""
    options = options or {}
    cap = _BY_NAME.get(backend)
    if cap is None:
        raise QuantumError(f"unknown backend {backend!r}; choose from {sorted(_BY_NAME)}")
    if type(n_qubits) != int or n_qubits < 1:
        raise QuantumError("n_qubits must be a positive integer")
    if shots is not None and (type(shots) != int or shots < 1):
        raise QuantumError("shots must be a positive integer")
    if cap.max_qubits and n_qubits > cap.max_qubits:
        raise ResourceLimitExceeded(f"{cap.backend} backend is limited to {cap.max_qubits} qubits")
    ops = list(operations)
    block = int(options.get("block_size", 10))
    crossed = False
    for k, op in enumerate(ops):
        name = canonical_gate_name(op.name)
        if name not in cap.gates:
            raise QuantumError(f"{cap.backend} backend does not support {name} (operation {k})")
        if any(q < 0 or q >= n_qubits for q in op.qubits) or len(set(op.qubits)) != len(op.qubits):
            raise QuantumError(f"operation {k} ({name}) has invalid qubits {op.qubits} for {n_qubits} qubits")
        if cap.backend == "hierarchical" and block > 0:
            # Once a gate crosses a block the engine continues as MPS, which has no 3+ qubit gates.
            crossed = crossed or len({q // block for q in op.qubits}) > 1
            if crossed and name not in _LOCAL:
                raise QuantumError(f"hierarchical backend cannot run {name} (operation {k}) across blocks or after a bridge")
    if cap.requires and find_spec(cap.requires) is None:
        raise QuantumError(f"{cap.backend} backend needs the optional package {cap.requires}")
    if cap.backend == "distributed" and not (options.get("addresses") or options.get("workers_addresses")):
        raise QuantumError("distributed backend requires addresses=[('host', port), ...]")
    return {"backend": cap.backend, "qubits": n_qubits, "operations": len(ops), "exact": cap.exact,
            "scope": "gate, wire and dependency eligibility; not a memory or runtime guarantee"}


def check_backend(circuit: Any, backend: str, *, family: str = "typed", shots: int = 1024, **options: Any) -> dict[str, Any]:
    """Check a CircuitIR against a ``typed`` emulator backend or a ``legacy`` engine."""
    from .interop import as_ir
    c = as_ir(circuit)
    if family == "typed":
        from .execution_a17 import checked_preflight
        return checked_preflight(c, backend=backend, shots=shots)
    if family != "legacy":
        raise ValidationError("family must be typed or legacy")
    if not c.is_bound():
        raise ValidationError("legacy backends need bound parameters")
    if any(i.name == "measure" for i in c) and not c.has_mid_circuit_measurement():
        raise FeatureNotAvailableError("legacy engines sample every wire; remove explicit measurements")
    return check_legacy(c.n_qubits, c.to_legacy().operations, backend, shots=shots, options=options)


def support_matrix(circuit: Any, *, shots: int = 1024) -> list[dict[str, Any]]:
    """Accept or reject, with the reason, for every backend in both families."""
    from .backend_a12 import BACKENDS
    out = []
    for family, names in (("typed", list(BACKENDS)), ("legacy", [c.backend for c in LEGACY])):
        for name in names:
            try:
                check_backend(circuit, name, family=family, shots=shots)
                out.append({"family": family, "backend": name, "accepted": True, "reason": ""})
            except (QuantumError, ValidationError, FeatureNotAvailableError, ResourceLimitExceeded) as exc:
                out.append({"family": family, "backend": name, "accepted": False, "reason": str(exc)})
    return out


__all__ = ["LegacyCapability", "legacy_manifest", "check_legacy", "check_backend", "support_matrix"]
