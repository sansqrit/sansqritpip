# Sansqrit 2.0.0a19 — scientific acceptance closure
**Release date:** 22 December 2026. Builds on A18; engineering alpha, not production-certified.

## Scope and architecture
This release completes 45 previously partial roadmap acceptance rows, not 45 independent engines. Each row points to callable APIs and benchmark evidence. No other status is upgraded. A18's matrix engine, sparse/expression lookup, cache isolation, compiler, emulator, algorithms, DSL, business models and one-line functions remain in the package.

| New module | Core dependency | Outputs |
|---|---|---|
| information_a19 | statevector, Pauli algebra, quantum information, classical shadows | Actual Born/measurement counts, PSD tomography, estimation errors, intervals and shot accounting |
| qec_a19 | stabilizer algebra, coset MAP, GF(2), weighted matching | Distance/erasure witnesses, exact vs sampled failure, timing, same-data decoder comparison |
| dynamics_a19 | SciPy DOP853, density physics, channels and control | Time-dependent evolution, physical validation, convergence and analytical reference comparisons |
| models_a19 | Mixed-radix local state and Fock operators | Typed circuits, sampling, memory limits, cutoff convergence |

### Quick starts
```python
import sansqrit as sq
from sansqrit.quantum.circuit_ir import bell_circuit
from sansqrit.quantum.observables import PauliSum
import numpy as np

print(sq.grouped_expectation(bell_circuit(), PauliSum(2, {"ZZ":1, "XX":0.3})))
print(sq.stabilizer_benchmark("steane7", 0.04, trials=4000, seed=42))
print(sq.compare_decoders(5, .12, trials=1000, seed=5))
print(sq.rabi_ramsey([0, .001, .002], drive_rad_per_second=1000,
                     detuning_rad_per_second=300, pulse_seconds=np.pi/2000))
from sansqrit.models_a19 import shift, fourier
c = sq.QuditCircuit((2,3,5)).append(fourier(3), (1,)).append(shift(5), (2,))
print(c.sample(1024, seed=1))
print(sq.fock_convergence())
```

## Scientific contracts
Information: Pauli settings are independently sampled from a specified simulated preparation. Raw linear tomography is projected to a physical density. Hoeffding radii apply to linear expectations; nonlinear metrics report empirical repeated-seed spread, not valid confidence intervals. Relative entropy is compared using the same explicitly disclosed ridge on exact/estimated states. CHSH is an ideal simulated experiment, not a loophole-free Bell test. Grouped readout retains covariance. QFI estimator is for pure states and a single Pauli/2 generator.

QEC: one logical qubit, exact ideal-syndrome IID depolarizing coset MAP up to nine physical qubits. Wilson intervals are fixed-trial marginal intervals, not adaptive sequential confidence intervals. Repetition protects bit flips only. MWPM supports graphlike single/two-detector columns with nonnegative weights; rejects hyperedges and unreachable defects; defect matching is exponential, bounded. BP nonconvergence explicitly counts as a failure. Local plugin registry only; third-party integration and hardware remain open.

Dynamics: piecewise-linear H(t), constant jump matrices including square-root rates, dense dimension <=16. Integration restarts at time knots and checks trace, Hermiticity and positivity. Refinement is an observed error estimate, not a formal global bound. No device calibration. Frequencies given in rad/s and durations in seconds for pulse experiments. Telegraph analysis uses simulated stationary samples, not measured hardware; spectral repeat spread is descriptive.

Models: dimensions are explicit, subsystem zero is most significant; local gate dimension <=256, state <=2^20 elements, 64 MiB stored matrices, work <=200 million dimension-times-elements. No implicit embedding into qubits or external hardware compilation. Photonic references assume a lossless splitter and squeezed vacuum and report exact analytic missing probability for that reference only.

## Reproduce
```bash
python -m pip install -e .
python -m unittest discover -s tests -p test_a19_development.py -v
python tools/validate_a19.py a19_benchmarks.json
```
The release kit contains the completed-feature register, complete remaining queue, exact output of the experiments, test logs, source distribution, portable wheel, native Linux CPython 3.12 wheel and SHA256 checksums.

## Not closed
381 prior partial rows remain including commercial field evaluations and real data baselines, advanced QML, hardware/provider qualification, calibrated noise, scalable fault tolerance, distributed/GPU validation and other acceptance work. Another 501 items remain unavailable and 28 outside this package. Actual Windows folder, GPU/QPU devices, external provider SDKs, PyPI publication and production certification are not assumed or verified. A19 does not claim arbitrary 500-qubit statevector simulation or quantum commercial advantage.
