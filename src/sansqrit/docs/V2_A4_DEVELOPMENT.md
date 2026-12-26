# Sansqrit 2.0.0a4 — Matrix acceleration and domain expansion

Engineering alpha built on the actual 2.0.0a3 package. Retains the Alpha 3 APIs and legacy examples. See V2_A3_ARCHITECTURE.md for prior architecture and the roadmap catalog for individual acceptance criteria.

## Architecture

```mermaid
flowchart TD
    A[Python SDK / CLI / legacy DSL] --> B[Typed CircuitIR / ProblemIR]
    B --> C[Compiler pass manager]
    C --> D[Decomposition / topology / basis / directed CNOT correction]
    D --> E[Target ISA validation / dependency graph / ASAP-ALAP schedules]
    E --> F[Typed emulator]
    F --> G[Matrix Intelligence Core]
    G --> H[Symbolic coordinate terms / formula fingerprints]
    H --> J[Native coefficient binding / grouped complex accumulation]
    H --> K[SQLite compressed formula CAS]
    G --> L[Adaptive CSR / dense BLAS / coordinate kernel]
    G --> M[Local gate block / expression recipe cache]
    M --> N[Exact sparse / dense / separable product state]
    F --> O[Existing stabilizer and approximate MPS]
    A --> P[Quantum algorithms / gradient / measurement / QML]
    P --> F
    A --> Q[Existing data connectors / bounded batches]
    Q --> R[SQLite checkpoint CAS]
    Q --> S[23 runnable decision functions]
    S --> T[Domain model / HiGHS solving / independent constraint checks]
    T --> U[Evidence passport / artifact]
```

## Matrix Engine

The structural formula cache remains distinct from numeric coefficients and from the numeric matrix CAS. The native binder groups a term's output coordinate into an integer slot, gathers two complex128 coefficients using NumPy index arrays, multiplies and reduces real/imaginary results through NumPy bincount. Coordinates are Python integers; group IDs are bounded by number of stored terms rather than physical width. NumPy/SciPy run compiled numerical kernels; there is no new custom C++ or Rust extension.

```python
import sansqrit as sq
a=sq.SparseMatrix.from_dense([[1,2],[3,4]])
b=sq.SparseMatrix.from_dense([[5,6],[7,8]])
engine=sq.MatrixEngine()
plan=engine.plan(a,b)
print(plan.formulas())
coords, vals=plan.bind_values([1,2,3,4],[5,6,7,8])
print(coords, vals)
store=sq.FormulaStore("plans.sqlite")
key=store.put(plan)
restored=store.get(key)
print(restored.evaluate_native(a,b).to_dense())
result, chosen=engine.multiply_adaptive(a,b)
print(chosen, result.to_dense())
```

Additional APIs: `FormulaPlan.selected` evaluates requested coordinates after a complete symbolic plan exists; `fingerprint` identifies shapes and coordinate patterns; `MatrixEngine.tensor_product` computes bounded explicit Kronecker support; `multiply_chain` uses dense-shape dynamic programming with adaptive execution, not an optimal sparse-fill cost model. `FormulaStore` persists versioned compressed JSON, explicit complex128 precision, structure, numeric slot indices and product terms; validates digests, term cardinality and slot consistency on reads. Store capacity measures compressed payload bytes, not SQLite total disk size or RSS. The plan does not cache answers for new values. Native `bind_values` accepts coefficients that become zero; plan pattern validation applies when binding SparseMatrix objects.

Adaptive multiplication chooses bounded native BLAS or SciPy CSR for addressable dimensions when modeled allocations fit; otherwise uses the coordinate formula engine. This is a heuristic, not a performance oracle. Numeric memory estimates are not hard total-process resource caps. Full canonical SparseMatrix reconstruction remains a substantial overhead.

## Compiler

```python
from sansqrit import CircuitIR, CompilerTarget, compile_circuit, schedule_circuit
c=CircuitIR(3).ccx(0,1,2)
target=CompilerTarget(coupling=((0,1),(1,2)),
                      basis=frozenset({"H","T","Tdg","CNOT"}),directed=True)
artifact=compile_circuit(c,target=target,verify=True)
print(artifact.manifest())
print(schedule_circuit(artifact.circuit,{"H":1,"T":1,"Tdg":1,"CNOT":3}))
print(artifact.export("dot"))
```

Added exact three-wire Toffoli, CCZ and Fredkin synthesis; arbitrary one-qubit Euler decomposition to U3 with phase retained when bound and unconditional; directed CNOT reversal through H conjugation (requires H in basis); target gate and coupling validation; artifact source and circuit SHA-256; JSON/DOT dependency graph; scheduling using caller-supplied common-unit durations. ASAP/ALAP respect quantum wire and classical bit dependency order. No crosstalk, resource calendars, calibration, hardware timing quantization or optimal routing. The directed model applies specifically to CNOT; other supported two-wire gates assume symmetric connectivity. General multi-control decomposition beyond the three-wire cases remains unimplemented.

`CompilerPass` and `PassManager` allow trusted caller-supplied Python transformations with optional pre/postconditions and bounded operation counts. `compile_circuit(..., passes=[...], callback=...)` runs custom passes, then built-in passes. Callback receives a copy and trace. User passes are not sandboxed, and package discovery is not implemented. Exact verification remains small bound gate-only circuits, not arbitrary dynamic circuit equivalence. SQIR/QASM export restrictions inherited. Use `export("graph")` for JSON and `export("dot")` for DOT text.

## Quantum emulator, algorithms and QML

The new product-state sampler stores two amplitudes per wire and supports single-wire unitary blocks/SWAP with terminal measurement. Auto chooses it for compatible wide circuits when dense memory does not fit and expanded amplitudes were not requested. Entangled circuits cannot use it. 500 Hadamard wires can be sampled without materializing 2^500 amplitudes. GHZ structured sparse support remains verified from Alpha 3. No generic 500-qubit simulation claim.

```python
c=sq.CircuitIR(500)
for q in range(500):
    c.h(q)
print(sq.Emulator().run(c,backend="product",shots=8,seed=1).metadata)
```

Quantum research interfaces live in `sansqrit.quantum.advanced`: single Pauli evolution, first/second order Trotter products, bounded continuous-time adjacency walk, state tomography with PSD projection, randomized local Pauli classical shadows with estimated standard errors, readout calibration inversion and probability projection, polynomial zero-noise extrapolation from caller-supplied measurements, analytic adjoint statevector gradient for supported single-angle gates and exact synthetic local density noise. These are local reference models with explicit limits; not hardware-characterized device noise, general process tomography, automatic noise-scale orchestration, or measured quantum advantage.

`QuantumKernelModel(task="classification"|"regression")` offers fit/predict using fidelity kernels and train-only standardization. `angle_map` uses reuploading and nearest-neighbor CNOTs. `time_windows` supplies chronological input/target pairs; callers must split temporally. `project_kernel_psd` reports correction and minimum eigenvalue, not an out-of-sample transform. Research model validation, calibrated uncertainty, benchmarking, and hardware integration remain pending.

## Commercial decision functions

14 new registered models are runnable via the existing `sq.run` engine, verified against their compiled deterministic LP/MILP constraints. They are intentionally declared partial roadmap implementations because held-out domain data, full business constraints and quantum comparisons remain outstanding.

| Function | Model |
|---|---|
| retail.assortment_optimization | Binary value/resource selection |
| retail.shelf_allocation | Binary product display selection |
| climate.emissions_abatement_portfolio | Binary measures with capacity limits |
| manufacturing.robot_task_assignment | Capacity and eligibility assignment |
| retail.fulfillment_assignment | Capacity/eligibility constrained order assignment |
| technology.cloud_workload_placement | Single-resource host assignment |
| energy.refinery_blending | Fixed total linear blend and quality intervals |
| agriculture.food_formulation | Ingredient cost and nutrient intervals |
| public.emergency_resource_placement | Budgeted weighted coverage |
| construction.facility_allocation | Budgeted facility coverage |
| climate.environmental_sensor_placement | Budgeted sensor coverage |
| manufacturing.production_lot_sizing | Inventory, production capacity, setup and holding costs |
| energy.storage_dispatch | Charge/discharge mode, efficiency, terminal energy |
| telecom.spectrum_assignment | Interference graph channel assignment |

```python
r=sq.run("retail.assortment_optimization",values=[5,8,4],
         resource_use=[[1,2,1]],capacities=[2])
print(r.solution,r.objective,r.passport.verified)
print(sq.describe("energy.storage_dispatch"))
```

All new models reject unsupported simulator/hardware modes and explicit quantum comparisons. They report actual HiGHS status and recomputed objective/constraints; not validated financial, medical, emergency or operational decision advice. Use meaningful synthetic or approved domain data. No external writeback.

`CheckpointStore` adds durable per-stream monotonically increasing offsets using SQLite compare-and-set, idempotent repeats of the same offset/snapshot, and stale-write rejection. A connector must supply replayable offsets and coordinate commit with downstream side effects. No built-in authenticated streaming broker or exactly-once integration.

## Release boundaries

71 previously unavailable roadmap rows promoted (20 available, 51 partial under scoped criteria); 1,011 remain unavailable. This does not mean 71 production features. Alpha 4 has 23 runnable decision functions. Actual package validation includes 38 unittest tests (22 prior Alpha 3 and 16 new Alpha 4), with randomized loop fixtures inside. Full historical pytest and optional SDK suites must run in CI before public release; no PyPI publishing or Git push performed. Original master roadmap is retained, not replaced with reduced coverage. See the external validation kit for exact benchmark timings, catalog and deltas.
