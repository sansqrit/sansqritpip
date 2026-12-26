# Alpha 30: a compiler you can look into

This release closes 14 roadmap rows (6 partial, 8 not available before). 474 rows of the A20 backlog remain open: 168 partial, 278 not available and 28 outside the package.

Everything ran on one computer. No cloud service, device or GPU was used. [Which compilers keep the meaning of a circuit](COMPILER_BOARD.md) lists every result, also those of other compilers.

| module | what it does |
|---|---|
| `rewrite_a30` | proven rewrite rules, and one normal form for circuits |
| `pipeline_a30` | passes that share analyses, source lines, a learned choice of passes |
| `shape_a30` | ansatz circuits, and orders that suit sparse states and tensor trains |
| `report_a30` | a page that explains a compilation |
| `service_a30` | the compiler as a local service, with a circuit editor |
| `metrics_a30` | numbered measurements from running jobs |
| `board_a30` | which compilers are right on which circuits |

## Compile and see what happened

```python
from sansqrit.pipeline_a30 import compile_source
from sansqrit.report_a30 import compiled_document, explain_page, report_document

text = """simulate(3) {
    q = quantum_register(3)
    c = classical_register(1)
    H(q[0])
    H(q[0])
    CNOT(q[0], q[2])
    measure(q[2], c[0])
}
"""
result = compile_source(text, file="demo.sq")
print(result.listing())
print(result.removed())

page = explain_page(compiled_document(result))
print(report_document(page)["file"], len(page) > 1000)
```

`listing` shows the output with the source lines beside it. `removed` says which lines left no instruction and why. Give a `DeviceProfile` as the second argument to compile for a device. A mistake in the program raises `ValidationError` with the line in `details["line"]`.

The page is a single file without scripts. It contains the compiled artifact, so `report_document` can read it back and check it. Point at a source line to mark what came from it.

## The circuit editor and the service

```text
python -m sansqrit.service_a30 --home compiled
```

This prints an address and a token. Open the address in a browser and enter the token. Place gates with the mouse or the keyboard; the `.sq` program next to the circuit follows each change. "Compile" shows the report.

Programs can use the same address:

| call | result |
|---|---|
| `POST /v1/compile` | starts a compilation of `{"file": "bell.sq", "source": "..."}` |
| `GET /v1/jobs/<id>` | state, error with source line, version of the result |
| `DELETE /v1/jobs/<id>` | cancels, also while the job is running |
| `GET /v1/programs/<file>/versions/<n>` | the artifact; add `/report`, `/qasm3` or `/sq` for other forms |

A version never changes. The same input gives the same version again. The service listens on this computer only and refuses calls without the token. Anyone who has the token can compile and read all results: it is a service for one person or team, not for the internet.

## Rules

```python
from sansqrit.quantum import CircuitIR
from sansqrit.rewrite_a30 import Rule, form_key, rewrite

c = CircuitIR(3).cx(0, 1).rz(0.3, 1).z(0).cx(0, 1).h(2).h(2)
smaller, report = rewrite(c)
print([i.name for i in smaller], report["rules"])

print(form_key(CircuitIR(2).h(0).x(1)) == form_key(CircuitIR(2).x(1).h(0)))
print(Rule.parse("S 0; S 0 -> Z 0").text)
```

A rule is proved before it is used; `Rule.parse("H 0 -> X 0")` raises an error. The normal form knows only that gates commute. Two circuits with the same matrix can therefore have different keys, but two circuits with the same key always do the same.

`PassChooser` learns from circuits that you compile with it which passes suit which circuit. In our study it learned from 30 circuits on three devices:

| expected loss, sum | new circuits | new circuits and new devices |
|---|---|---|
| default passes | 6.39 | 5.41 |
| best fixed sequence | 5.29 | 4.66 |
| learned choice | 5.26 | 4.66 |
| all sequences tried | 5.24 | 4.66 |
| time of the learned choice / of trying all | 2.6 s / 15.3 s | 2.1 s / 11.2 s |

The loss is calculated from the error rates in the device profile. The learned choice is hardly better than the best fixed sequence. If you do not want to train anything, use `rewrite, blocks, rewrite`.

## Circuits with a known shape

```python
from sansqrit.quantum import CircuitIR
from sansqrit.quantum.parameters import Parameter
from sansqrit.shape_a30 import ansatz_compile, ladder_circuit, pack_support, pauli_circuit, sparse_run, structured_workloads

a = Parameter("a")
terms = [("XXYZ", a), ("YXXZ", a * -1), ("ZZII", 0.4)]   # the last letter belongs to qubit 0
short, report = pauli_circuit(terms, 4)
print(report["cnots"], sum(len(i.qubits) > 1 for i in ladder_circuit(terms, 4)))

adders = structured_workloads()["5 adders of 3 bits"]
print(sparse_run(adders)[1]["peak"], sparse_run(pack_support(adders)[0])[1]["peak"])
```

`ansatz_compile` also uses that all qubits start in 0. Its result gives the same state, not the same matrix. Two-qubit gates for a UCCSD ansatz:

| modes | reference | rewriting only | `pauli_circuit` and `ansatz_compile` | time |
|---|---|---|---|---|
| 4 | 64 | 36 | 23 | 0.8 s |
| 6 | 272 | 138 | 59 | 4 s |
| 8 | 1312 | 604 | 253 | 29 s |

`structure_study` compares a circuit as written, after the general compiler and in the new order:

| circuit | amplitudes, general compiler | amplitudes, new order | bond, general compiler | bond, new order |
|---|---|---|---|---|
| 4 adders of 4 bits | 65536 | 16 | 1 | 1 |
| 5 adders of 3 bits | 32768 | 8 | 1 | 1 |
| 4 searches in 4 bits | 65536 | 65536 | 2 | 2 |
| chain of 16 qubits with shuffled names, 2 layers | 65536 | 65536 | 256 | 4 |
| the same with 3 layers | 65536 | 65536 | 256 | 8 |

The order helps a sparse simulation when parts of the circuit return to few basis states. It does not help when the final state itself is wide, as in the searches. The bond is the largest one during the run, with an allowed loss of 1e-12 per cut.

## Measurements from running jobs

```python
import tempfile
from pathlib import Path
from sansqrit.metrics_a30 import MetricLog

log = MetricLog(Path(tempfile.mkdtemp()) / "metrics.db")
w = log.writer("team-a", "job-1")
for step in range(3):
    w.emit("loss", 1 / (step + 1), step=step)
w.checkpoint({"step": 2})
w.end("done")
print([(e.seq, e.name, e.value) for e in log.read("team-a", "job-1")])
log.close()
```

A restarted job calls `writer` and `restore` and goes on. An event `restarted` tells readers from which event on the values come again. If a reader that uses `commit` falls behind, gauges are thinned out and counted, while counters and states wait. All processes must run on one computer, because the log is an SQLite file.

## Building the same files again

```text
pip install -r release/build-requirements.txt
python tools/reproducible_build.py verify --out dist
```

This builds twice in different folders. Both wheels must be equal to the last byte, both source archives too, and every packed file must have the hash in `release/manifest.json`. Known reasons why your archives can still differ from ours:

- **Compression.** Python versions come with different versions of zlib. The archive then has another hash although every file in it is equal. The hash of the archive is therefore compared only on the Python version and system that recorded it.
- **Line endings.** The tool reads Windows line endings as Unix ones. A plain `python -m build` does not, so its files differ after a checkout with Windows line endings.
- **Build tools.** Other versions of `setuptools` or `wheel` write other metadata. The requirements file pins them.
- **Permissions.** Folders without Unix permissions, as on Windows, are recorded with fixed modes. The tool sets them.
- **Time.** All files carry the date 1 January 2025.

The files are not signed. A signature only says something if the owner of the project makes it with a key that others know.

## Fixed

- Errors in `.sq` programs named the line of the translated program, not of yours. They now name your line.
- `from_qiskit` ignored that Qiskit's transpiler can leave the qubits in another order. It now keeps that order in `metadata["qiskit_final_index_layout"]`.
- `zx_simplify` stopped with an error when the check found no proof in time. It now leaves that part of the circuit unchanged and says so. This is also corrected in Alpha 29.
