# Sansqrit 2.0.0a20 — verified acceptance closure

**Release date:** 22 December 2026. Cumulative engineering alpha based on A19.
A20 closes 46 formerly partial roadmap acceptance rows, not 46 separate engines. It adds seven modules and a matrix-engine integration; prior APIs remain included. The completed register records bounded acceptance and independently reproducible tests. 335 partial, 501 unavailable and 28 out-of-package items remain.

## Architecture and interfaces

| Layer | Module | Main path |
|---|---|---|
| Matrix intelligence | matrix_a20 | SparseMatrix → packed row dictionary/deltas → immutable chunk root → structure-only selected formula plan → changed-content binding |
| Business ingestion | stream_a20 | Transactional source writes → trigger change log → local sink/outbox/checkpoint → acknowledged outbox ID |
| QML | qml_a20 | Validated native feature maps, sparse prefix state prep, time-split training, Born maximum likelihood, shift/adjoint and shot-budget evidence |
| Network and MBQC | network_a20 | Explicit topology → geometric link attempts → memory and swap model → conditional Bell visibility and sampled Pauli errors; exact graph and cluster patterns |
| Fault-tolerant compilation | qec_a20 | Steane encoded inputs → transversal Clifford lowering → gate ranges → isometry and ideal single-fault checks |
| Circuit cutting | cutting_a20 | One crossing CNOT → four bra-ket products → local Pauli measurements → reconstruction/error radius |
| Observable execution | heisenberg_a20 | Backward local Pauli expansion, skip identity cones, bound work; explicit optional truncation |
| Control | control_a20 | Finite echo, GRAPE, 3-level DRAG, adaptive adiabatic experiments |

## Quick starts

```python
import sansqrit as sq
from sansqrit import SparseMatrix
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as d:
    engine = sq.MatrixEngine()
    store = engine.sparse_chunk_store(Path(d) / "matrices.db")
    n = 1 << 500
    a = store.put(SparseMatrix.from_entries((n,n), {(0,0):1, (0,n-1):2}))
    b = store.put(SparseMatrix.from_entries((n,n), {(0,0):3, (n-1,0):4}))
    plan = engine.chunk_formula_plan(store, a, b, [(0,0)])
    assert plan.evaluate(store,a,b)[0,0] == 11
    a_new = store.put(SparseMatrix.from_entries((n,n), {(0,0):2, (0,n-1):3}))
    assert plan.evaluate(store,a_new,b)[0,0] == 18

    cdc = sq.SQLiteCDC(Path(d) / "business.db")
    cdc.write([{"event_id":"order-1","id":"order","op":"upsert","row":{"quantity":2}}])
    cdc.consume()
    assert cdc.snapshot()["order"]["quantity"] == 2
    # Acknowledge only after your external consumer completes its own
    # idempotent transaction, using the sequence as idempotency key.
    print(cdc.read_outbox())
```

```python
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.quantum.observables import PauliSum
import numpy as np
import sansqrit as sq

r = sq.sparse_preparation(24, {0:0.6,(1<<24)-1:0.8j})
print(r["fidelity"], r["depth"])
print(sq.verify_steane(CircuitIR(2).h(0).cx(0,1)))
print(sq.forecast_backtest(np.sin(np.arange(80)/7),
                           train_end=40, validation_end=60))
net = sq.QuantumNetwork([sq.Link("A","B",1,.001,.9),
                         sq.Link("B","C",1,.001,.8)])
print(sq.teleport_link([.6,.8j],net,"A","C",trials=1000)["teleport_expected_fidelity"])
```

## Core storage and calculation contract
Packed row format SQR1 explicitly records coordinate width (1–500 bits), count, delta bit width, code bit width and dictionary length. Complex values are stored as exact little-endian IEEE complex128 component bytes; sub-byte codes and sorted nonnegative column gaps are canonical. Upper limits apply to count/bytes/width before decode. SHA-256 binds each row chunk and versioned SQCSR1 root manifest; identical chunks are reused and transactions roll back on quota exceedance. No live root is silently evicted. Physical database size is measured separately from logical bytes including digests; SQLite metadata can dominate small payloads. The manifest is read wholly for root verification, then only needed row chunks are retrieved. Formula plan validates touched row patterns on rebinding. There is no precomputed table of arbitrary 2^500 values; sparse support can grow exponentially. Never use an untrusted database as an authenticated source.

## Data reliability
SQLite writes require immutable event IDs. Triggers capture operations and tombstones in the same source transaction. Replay commits mirror row, outbox item and progress atomically; actual process-exit recovery is tested. Duplicate IDs after newer updates do not overwrite state. Pending logical-byte and count limits include outbox; ledger cap refuses further requests rather than unsafe eviction. This is not a hard process memory guarantee (DATA-045 remains open). Outbox exactly-once is local only; external actions need idempotency and authenticated transports. Ready-file polling requires a cooperating producer using atomic publication (the helper uses exclusive hard-link creation) on a supported trusted filesystem. No cloud stream or remote WAL connector claimed.

## Scientific contracts
QML split is chronological by target; all inputs precede target, train-only scaling and validation-only model tuning. Test predictions assume realized history at each forecast origin. Residual interval coverage is descriptive, not a calibrated time-series CI. Born training uses exact circuit probabilities, independent held-out empirical distribution and a categorical comparator of equal expressive power; no quantum advantage. Sparse preparation permits up to 32 data wires with a clean ancilla, logical multi-controls and reported numerical verification roundoff threshold. Adjoint refuses incompatible noise. Gradient timings include thread-pool setup; Python traced memory is not RSS. Finite-width gradient variance cannot establish asymptotic barren plateau behavior.

Steane lowering supports eight named transversal Clifford operations (not T); encoded inputs, perfect block recovery and known single input Pauli faults only. Ideal reused ancilla checks do not model hook faults, noisy syndrome gadgets or full FT architecture. Network model uses independent geometric attempts and Werner link errors, exponential memory, bounded cycle and attempt counts, discard on swap failure, heuristic route cost; no actual quantum network/security proof. BB84 does not generate secure keys. One-CNOT cutting uses local sampled Pauli expectations, conservative simultaneous sampling and product error radius. Pauli expansion supports local gates <=3 wires, 1–500 logical width; refusal on exact work/term cap or explicitly selected truncation, operator L1 bound for intentionally dropped coefficients and separately reported numerical discarded magnitude (not a formal floating-point error certificate). No universal speedup. Control experiments are synthetic, not calibrated hardware.

## Reproduction
```bash
python -m pip install -e .
python -m unittest discover -s tests -p test_a20_development.py -v
python tools/validate_a20.py a20_benchmarks.json
```
The kit includes source archive, portable wheel, native Linux CPython 3.12 wheel, benchmark JSON, test/build logs, completed and remaining CSV registers, SHA256 checksums, and a Windows extraction helper. Existing A19 top-level version smoke check was generalized to the v2 alpha series so it remains meaningful in cumulative releases; A20 tests assert exact release version. External commercial, production deployment and third-party SDK/QPU/GPU validation remain open. Windows workspace and PyPI publication not performed.
