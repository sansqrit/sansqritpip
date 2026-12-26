# Alpha 43: more places to run, read and write

Small scientific workloads, symbolic checks, distributed work over MPI, Dask and Ray, lowering to hardware forms, three data
sources and signed packages. Each optional part needs its own package and says so when it is missing. No device, cloud
account or hosted service is used.

| Extra | Packages | For |
|---|---|---|
| `sansqrit[symbolic]` | sympy | `symbolic_a43` |
| `sansqrit[cluster]` | mpi4py, dask, ray (and an MPI library, for example `mpich` or `impi-rt`) | `cluster_a43` |
| `sansqrit[lakehouse]` | deltalake, pyiceberg, pyarrow | Delta and Iceberg tables |
| `sansqrit[graph]` | kuzu | graph database |
| `sansqrit[sign]` | cryptography | signed packages |

## Science (`science_a43`, `symbolic_a43`)
```python
from sansqrit.science_a43 import schwinger_study, sensing_study
from sansqrit.quantum.circuit_ir import CircuitIR

study = schwinger_study(4)
assert study["trotter"][-1]["state_error"] < study["trotter"][0]["state_error"]
assert sensing_study(4, dephasing=0.05)["fisher_ghz"] < 16
```
`model_report` covers QUBO and Ising models, `robust_pulse_study` compares an optimised with a square X pulse.
`symbolic_unitary`, `prove_equivalent` and `symbolic_expectation` give formulas for circuits of up to 4 qubits;
`prove_equivalent` returning `False` means "not shown".

## Distributed work (`cluster_a43`)
```python
from sansqrit.cluster_a43 import plan_distribution, run_tasks
from sansqrit.quantum.circuit_ir import CircuitIR

plan = plan_distribution(CircuitIR(8).h(7).cx(7, 0), 4)
assert plan["bytes_sent_per_rank"] > 0
out = run_tasks("serial", [{"circuit": CircuitIR(100).h(0).cx(0, 99).to_dict(), "sparse": True}])
assert len(out["results"][0][0]) == 2
```
`run_mpi` runs inside `mpiexec`; `run_tasks` also takes `"dask"`, `"ray"` or `"mpi"`. Ray's usage report is switched off.
Checked on one computer only; nothing about speed or several computers follows.

## Hardware forms (`lowering_a43`)
`route_moves` places qubits of a movable-atom grid so atoms travel less, `lower_to_waveforms` and `lower_analog` sample the
drives and refuse what breaks the declared limits, `to_quilt` writes Quil-T for calibrated gates and `check_quilt` parses it
with pyQuil. Nothing is sent to a device and no pulse is run.

## Data (`sources_a43`)
`read_delta` and `read_iceberg` read one version of a table and give a checksum; `read_kuzu` reads nodes and weighted edges
of a Kuzu database (that project is no longer developed by its makers); `extract_fields` reads `label: value` lines from
text, HTML and Word files, lists every doubt, and `confirm` requires a person to state each value. No PDF or images.

## Signed packages (`market_a43`)
`build_package`, `publish`, `verify_package`, `install`: Ed25519 signatures over a manifest with the digest of every file.
A signature says who packed the files, not that they are safe. The index is a folder, not a hosted marketplace.

## References
- Kogut, Susskind, lattice formulation as used by Martinez et al., *Real-time dynamics of lattice gauge theories with a few-qubit quantum computer*: <https://arxiv.org/abs/1605.04570>
- de Fouquieres et al., *Second order gradient ascent pulse engineering*: <https://arxiv.org/abs/1102.4096>
- Giovannetti, Lloyd, Maccone, *Advances in Quantum Metrology*: <https://arxiv.org/abs/1102.2318>
- Bluvstein et al., *A quantum processor based on coherent transport of entangled atom arrays*: <https://arxiv.org/abs/2112.03923>
- The Quil and Quil-T specification: <https://github.com/quil-lang/quil>
