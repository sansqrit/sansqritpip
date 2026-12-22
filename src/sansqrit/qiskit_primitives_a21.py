"""Qiskit V2 primitives that execute on Sansqrit's reference simulator.

Importing this module requires Qiskit (``pip install sansqrit[qiskit]``).
"""
from __future__ import annotations

import math

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded

try:
    from qiskit.primitives import (BaseEstimatorV2, BaseSamplerV2, BitArray, DataBin, PrimitiveJob, PrimitiveResult, PubResult,
                                   SamplerPubResult)
    from qiskit.primitives.containers.estimator_pub import EstimatorPub
    from qiskit.primitives.containers.sampler_pub import SamplerPub
except ImportError as exc:  # pragma: no cover - exercised only without Qiskit
    raise FeatureNotAvailableError("Qiskit primitives need Qiskit. Install with: pip install sansqrit[qiskit]") from exc

from .interop import from_qiskit
from .quantum.observables import PauliSum
from .quantum.primitives import Estimator
from .quantum.simulator import StatevectorSimulator

MAX_SHOTS = 1_000_000


class SansqritEstimator(BaseEstimatorV2):
    """``precision=0`` is exact; otherwise each measurement basis uses ``ceil(1/precision**2)`` shots and
    ``stds`` is the sampled standard error."""

    def __init__(self, *, default_precision: float = 0.0, seed: int | None = None) -> None:
        self.default_precision = default_precision
        self.seed = seed

    def run(self, pubs, *, precision: float | None = None):
        pubs = [EstimatorPub.coerce(p, self.default_precision if precision is None else precision) for p in pubs]
        job = PrimitiveJob(self._run, pubs)
        job._submit()
        return job

    def _run(self, pubs):
        return PrimitiveResult([self._pub(p) for p in pubs], metadata={"version": 2, "backend": "sansqrit-statevector"})

    def _pub(self, pub):
        shots = None if not pub.precision else math.ceil(1 / pub.precision ** 2)
        if shots is not None and shots > MAX_SHOTS:
            raise ResourceLimitExceeded("requested precision exceeds the shot budget")
        circuits, observables = np.broadcast_arrays(pub.parameter_values.bind_all(pub.circuit), pub.observables)
        evs, stds = np.zeros(circuits.shape), np.zeros(circuits.shape)
        estimator = Estimator(seed=self.seed)
        for ix in np.ndindex(*circuits.shape):
            terms = dict(observables[ix].items())
            if any(set(label) - set("IXYZ") for label in terms):
                raise FeatureNotAvailableError("only Pauli observables are supported")
            r = estimator.run(from_qiskit(circuits[ix]), PauliSum.from_dict(terms, pub.circuit.num_qubits), shots=shots)
            evs[ix], stds[ix] = r.values[0], r.std_errors[0]
        return PubResult(DataBin(evs=evs, stds=stds, shape=evs.shape),
                         metadata={"target_precision": pub.precision, "shots_per_basis": shots})


class SansqritSampler(BaseSamplerV2):
    """Samples measured circuits, including mid-circuit measurement and single-bit feed-forward."""

    def __init__(self, *, default_shots: int = 1024, seed: int | None = None) -> None:
        self.default_shots = default_shots
        self.seed = seed

    def run(self, pubs, *, shots: int | None = None):
        pubs = [SamplerPub.coerce(p, self.default_shots if shots is None else shots) for p in pubs]
        job = PrimitiveJob(self._run, pubs)
        job._submit()
        return job

    def _run(self, pubs):
        return PrimitiveResult([self._pub(p) for p in pubs], metadata={"version": 2, "backend": "sansqrit-statevector"})

    def _pub(self, pub):
        if pub.shots > MAX_SHOTS:
            raise ResourceLimitExceeded("shot budget exceeded")
        qc = pub.circuit
        if not qc.cregs:
            raise FeatureNotAvailableError("sampler circuits need a classical register")
        circuits = pub.parameter_values.bind_all(qc)
        regs = {r.name: [qc.find_bit(b).index for b in r] for r in qc.cregs}
        data = {n: np.zeros(circuits.shape + (pub.shots, (len(b) + 7) // 8), np.uint8) for n, b in regs.items()}
        seeds = np.random.SeedSequence(self.seed).spawn(max(1, circuits.size))
        for k, ix in enumerate(np.ndindex(*circuits.shape)):
            rng = np.random.default_rng(seeds[k])
            counts = StatevectorSimulator().run(from_qiskit(circuits[ix]), pub.shots, seed=int(rng.integers(2 ** 31)))
            # One row per shot keeps correlations between registers.
            shots = np.array([[int(x) for x in key[::-1]] for key, v in counts.items() for _ in range(v)], np.uint8)
            rng.shuffle(shots)
            for name, bits in regs.items():
                row = shots[:, bits[::-1]]
                pad = -len(bits) % 8
                data[name][ix] = np.packbits(np.pad(row, ((0, 0), (pad, 0))), axis=1)
        return SamplerPubResult(DataBin(**{n: BitArray(a, len(regs[n])) for n, a in data.items()}, shape=circuits.shape),
                                metadata={"shots": pub.shots})


__all__ = ["SansqritEstimator", "SansqritSampler"]
