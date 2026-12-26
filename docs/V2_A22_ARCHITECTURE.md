# Sansqrit 2.0.0a22: synthesis, routing, algorithm circuits and error correction

**Release date:** 22 December 2026. Engineering alpha on top of A21. It closes 76 roadmap rows: 37 that were partial and
39 that were not available. 282 rows remain partial, 462 are not available and 28 belong outside the package, so 772 of
the 864 rows open at A20 are still open. The roadmap is not complete.

## Security fix

In every earlier release, including 2.0.0a21, a crafted `.sq` program could reach Python's `os` module through the names given
to it and run commands on the host, even with `SANSQRIT_SANDBOX=1`. It could also open files outside the workspace. Those
routes are closed. Do not run `.sq` files from people you do not trust on an older release.

- Programs no longer see `Path` or the Python modules `json` and `csv`. `json.loads`, `json.dumps` and `csv.reader` still work.
- `str.format`, frame attributes and array file writers are refused. Use f-strings or `str()`.
- `run_isolated` runs a program in a separate process with an empty environment, no file, network or process access, and limits
  on time, memory and output. On the command line: `sansqrit run program.sq --isolated`.
- The memory limit does not apply on macOS. Hosted services should also use a container or virtual machine.

## Corrected gates

These errors came from 0.3.6 and are also in 2.0.0a21.

- `ECR` had two signs missing, so it never entangled its qubits. It now matches the standard definition.
- The 0.3 engines applied `DCX` as a single CNOT. It is now two.
- The stabilizer engine refused `SX`, `SXdg`, `CY`, `DCX`, `iSWAP`, `ECR` and `MS`, which are Clifford gates.

`tests/test_a22_gate_conventions.py` compares gates across the engines. Results from circuits that used `ECR` or `DCX` in
earlier releases should be recomputed.

## Modules

| Module | Contents | Checked against |
|---|---|---|
| `synthesis_a22` | KAK, Shannon decomposition, state preparation, Clifford and Clifford+T synthesis, native gate sets | dense matrices, known CNOT counts |
| `routing_a22` | SABRE routing, placement, SWAP networks, timelines, decoupling, twirling | shortest-path baseline, exact equivalence |
| `algorithms_a22` | block encodings, QSP, QSVT, qubitization, amplitude estimation, walks | eigenvalues, SVD, exact sums |
| `evolution_a22` | imaginary time, Krylov, Lanczos, subspace expansion, variational linear solver | exact diagonalisation |
| `chemistry_a22` | STO-3G integrals, UCCSD, ADAPT, tapering, dissociation curves | published SCF energy for water, full CI |
| `fermion_a22` | matchgate simulator, spin and Hubbard lattices | state vectors, free-fermion energies |
| `qec_a22` | code families, detector models, two decoders, distillation, flags, thresholds | published parameters, Stim 1.16.0, PyMatching 2.4.0 |
| `isolation_a22` | restricted process for untrusted programs | escape attempts against each layer |
| `compiler_exports` | `load_qpy`, pinned QPY versions | Qiskit 2.6.3 |

No cloud service, GPU, cluster or quantum computer was used.

## Examples

Route a circuit and compare it with a simple baseline:

```python
from sansqrit.quantum import CircuitIR
from sansqrit.routing_a22 import compare_routing

c = CircuitIR(4).cx(0, 3).cx(1, 2).cx(0, 2).cx(1, 3)
r = compare_routing([c], [(0, 1), (1, 2), (2, 3)], seeds=(0, 1))
print(r["total_swaps"], r["baseline_total_swaps"], r["regressions"])
```

Molecular energy with a chemistry ansatz:

```python
from sansqrit.chemistry_a22 import molecule, uccsd

m = molecule(["H", "H"], [[0, 0, 0], [0, 0, 0.7414]])
r = uccsd(m)
print(r["energy"], r["error"], r["qubits"])
```

Decode a quantum LDPC code:

```python
from sansqrit.qec_a22 import OSDDecoder, code_capacity_model, gross_family, logical_error_rate

code = gross_family("72")
model = code_capacity_model(code, 0.03)
r = logical_error_rate(model, OSDDecoder(model), shots=500)
print(code.parameters(), r["logical_error_rate"], r["interval95"])
```

Run a program you did not write:

```python
from sansqrit.isolation_a22 import run_isolated

r = run_isolated('print("hello")', seconds=5)
print(r["output"], r["limits"])
```

## Limits

- Everything is classical simulation of small instances. Query and gate counts are not speed or advantage claims.
- Unitary synthesis stops at 6 qubits. Clifford+T rotation words come from a bounded search, so small error targets are refused.
- Integrals cover H, He, Li and O in the STO-3G basis.
- The decoders are Python references for checking results, not real-time decoders. BP+OSD is a heuristic: it misses about 0.5
  percent of three-qubit errors on the distance-7 colour code.
- Except where a test enumerates them, code distances are upper bounds with an explicit logical operator.
- Thresholds hold for the stated code, noise, decoder and distances only. Surface-code patches of distance 3 to 7 give about
  0.08 with union-find and bit flips; the toric code at distance 8 to 16 gives 0.0995, against the published 0.099.
- Union-find makes more errors than minimum-weight matching: 171 against 133 on the same 20000 distance-3
  circuit-noise samples.
- Magic-state planning uses the assumptions it returns. Other factory layouts are smaller.
- Native gate sets are synthetic targets, not certification of a device.

## Sources

Bivariate bicycle codes [2308.07915](https://arxiv.org/abs/2308.07915); generalised bicycle codes and BP+OSD
[1904.02703](https://arxiv.org/abs/1904.02703); combination sweep [2005.07016](https://arxiv.org/abs/2005.07016); union-find
[1709.06218](https://arxiv.org/abs/1709.06218); flag circuits [1705.02329](https://arxiv.org/abs/1705.02329); SABRE
[1809.02573](https://arxiv.org/abs/1809.02573); Shannon decomposition [quant-ph/0406176](https://arxiv.org/abs/quant-ph/0406176);
symmetric phase factors [2307.12468](https://arxiv.org/abs/2307.12468); iterative amplitude estimation
[1912.05559](https://arxiv.org/abs/1912.05559).
