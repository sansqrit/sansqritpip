# Alpha 42: plans you can check

Proofs for optimisation answers, repair of manual changes, lessons, split simulation, a bill of materials, and a few
business and file tools. Everything runs on one computer; no device or service is asked.

## Proofs and repair (`proofs_a42`, `override_a42`)
```python
from sansqrit.problem.ir import ProblemIR
from sansqrit.proofs_a42 import prove_infeasible, check_proof, objective_gap
from sansqrit.override_a42 import repair_plan

p = ProblemIR("shop", sense="max")
for name in ("a", "b", "c"):
    p.add_variable(name, vtype="binary")
p.set_objective({"a": 6, "b": 5, "c": 4})
p.add_constraint("space", {"a": 3, "b": 2, "c": 2}, "<=", 4)

gap = objective_gap(p, {"a": 1, "b": 0, "c": 0})
assert gap["bound"] >= 9 - 1e-6 and check_proof(p, gap["proof"])
fixed = repair_plan(p, {"a": 1, "b": 1, "c": 0}, pins={"a": 1})
assert fixed["solution"] == {"a": 1, "b": 0, "c": 0}

p.add_constraint("sales", {"a": 1, "b": 1, "c": 1}, ">=", 3)
proof = prove_infeasible(p)
assert proof["status"] == "infeasible" and check_proof(p, proof)
```
A proof is a tree of boxes with multipliers; `check_proof` uses fractions only. A variable without bounds, or a tree larger
than `max_nodes`, gives `"unknown"`, never a guess. Linear problems only.

## Drafting, column names, workflows (`drafting_a42`, `glossary_a42`, `workflow_a42`)
```python
from sansqrit.drafting_a42 import draft_problem
from sansqrit.glossary_a42 import Glossary

draft = draft_problem("maximize 3 chairs + 5 tables; chairs + 2 tables at most 40; chairs between 0 and 20")
assert draft["status"] == "drafted" and draft["assumptions"]
assert draft_problem("x at least 5; x at most 3")["status"] == "rejected"
assert not Glossary({"amount": ["value"], "net": ["value"]}).map_columns(["Value"])["ready"]
```
The drafting reads a small fixed form of English, not free text. An offline sample with a builder page:
`python -m sansqrit.workflow_a42 my-folder`.

## Lessons (`lessons_a42`)
`python -m sansqrit.lessons_a42 chsh` — CHSH, GHZ, Deutsch-Jozsa, teleportation, Grover and BB84. Each result is computed
by the simulator and compared with the textbook value; assumptions are printed. Ideal simulation.

## Split simulation (`distributed_a42`)
`ShardedRun(circuit, workers=4, checkpoint="run.npz")` runs a state vector in 4 local processes, counts the bytes they
exchange and restarts from the last checkpoint if one is lost. Up to 24 qubits by default. Not a network cluster, and not
faster than the single-process simulator at these sizes.

## Bill of materials (`sbom_a42`)
`build_sbom` writes CycloneDX with transitive dependencies of what is installed here, `license_report` applies an allow list
and reports unknown licenses, `audit_sbom` replays the list. No legal review and no vulnerability database.

## Files (`sciformat_a42`, `quil_a42`, matrix format)
`Quantity` keeps units, dimension names, coordinates and metadata through `.nc`, `.npz` and `.h5`.
`to_quil` writes every gate of the circuit IR; `check_quil` needs pyQuil and compares unitaries with its reference
simulator (no QVM was used). The sparse matrix files are described in [MATRIX_FORMAT.md](MATRIX_FORMAT.md).

## References
- Cheung, Gleixner, Steffy, *Verifying Integer Programming Results*: <https://arxiv.org/abs/1611.08832>
- Cleve, Høyer, Toner, Watrous, *Consequences and Limits of Nonlocal Strategies*: <https://arxiv.org/abs/quant-ph/0404076>
- De Raedt et al., *Massively parallel quantum computer simulator*: <https://arxiv.org/abs/quant-ph/0608239>
- Smith, Curtis, Zeng, *A Practical Quantum Instruction Set Architecture*: <https://arxiv.org/abs/1608.03355>
- CycloneDX specification: <https://cyclonedx.org/specification/overview/>
