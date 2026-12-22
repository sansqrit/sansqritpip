# Sansqrit Alpha 7 model and reproducibility cards

## Scope
The 1,393-item roadmap contains compound research, engineering, external, and commercial acceptance criteria. The 113 callable registry entries now include all 110 industry rows, plus other generic functions; callability is not full feature completion. Every one of the 78 newly callable industry names was executed in a synthetic fixture on this host, including the local ML-KEM test where OpenSSL supported it. No private/customer/clinical data.

## Matrix scalar palette
Input: finite complex128 coefficient slots of a reusable FormulaPlan. Exact-byte identity preserved, pairs deduplicated, accumulation remains numerical. Explicit pattern and memory guard. Timing excludes initial plan generation; report preparation separately. Palette bytes exclude Python objects, original plan and RSS. Compare directly with NumPy on identical slot order. Reproduce with python tools/benchmark_a7.py from source. Do not claim speed for arbitrary matrices or arbitrary 500-qubit state.

## Dynamic compiler verification
Branch-enumerated Kraus maps assembled into classical-outcome Choi matrices, ≤4 qubits by default, bounded branches, memory and operations. Compare the whole instrument, including final quantum states, without Monte Carlo. Global phase physically irrelevant for channels; unitary verification still compares exact phase. Symbolic templates require binding before proof.

## Industry optimization
LP/MILP decision functions accept explicit caller-provided model inputs. HiGHS output checked against original model constraints and objective. All new fixtures in tests/test_a7_development.py; expected objective asserted for every new LP/MILP registration. Optional QAOA comparator restricted to all-binary integer-coefficient models with ≤10 total qubits including slack. Exact QUBO enumeration compared to HiGHS; QAOA feasibility and objective independently reported. Failed QAOA does not override classical result. No domain-specific safety, actuarial, investment, engineering or clinical certification.

## Quantum ML
Train-only standardization, exact statevector fidelity kernel ridge vs fixed classical RBF kernel ridge, explicit holdout, exact feature-row overlap rejection. Binary 0/1 accuracy or RMSE, state preparation and kernel entries counted. ≤8 features, ≤256 train/test; no image ingestion or medical diagnosis, no model calibration or generalization guarantee.

## Chemistry and energy
Caller-supplied small Pauli Hamiltonian (≤5 wires), VQE vs exact diagonalization. Report convergence separately from valid numerical result. No electronic integral generation, molecular geometry search, clinical or materials design claim. Reaction barriers are supplied-Hamiltonian energy differences, not actual transition-state modeling. Excited states use variational deflation and report overlap/energy.

## Discrete expectations and scenario risk
≤16 outcomes, known probabilities and payoff. Prepare normalized coherent amplitudes, simulate Grover powers, fit binomial likelihood, compare exact mean and IID Monte Carlo; count shots and Grover queries separately. Quantiles estimated using finite CDF and monotone correction; synthetic only, not investment advice or market calibration.

## PQC and networks
OpenSSL local ML-KEM uses ephemeral generated test keys and equality check only. No secrets returned. No security review, cross-provider interoperability or production deployment claim. Independent-link network model assumes no decoherence; BB84 teaching simulation exposes only QBER and sifted counts, not usable keys.

## Advanced algorithms
QSP fixed-phase signal response, LCU explicit small block, classical Krylov/Ritz and subspace references, small modular permutation QPE Shor demonstration and exact-grid HHL circuit. Each bounded example has analytic or independent classical reference in tests; no industrial advantage.

## Run
```sh
python -m unittest discover -s tests -p 'test_a[34567]*.py' -v
python tools/benchmark_a7.py
```
Examples in examples/v2/alpha7_synthetic_inputs.json are hand-authored synthetic inputs, distributed with the package MIT license. Scope is local and educational. Prior Alpha 3–6 tests retained.
