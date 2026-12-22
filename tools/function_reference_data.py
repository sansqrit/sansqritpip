"""Collect every public function, class, method and CLI command from the installed package as JSON.

usage: python tools/function_reference_data.py out.json
The Function Reference document is generated from this file, so it always matches the code.
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
import warnings

import sansqrit as sq

MODULES = [
    # (module, section title, layer)
    ("sansqrit.registry", "Function registry", "Control plane"),
    ("sansqrit.functions", "Typed decision-function facade", "Surfaces"),
    ("sansqrit.contracts", "Typed contracts", "Foundations"),
    ("sansqrit.errors", "Errors and warnings", "Foundations"),
    ("sansqrit.problem.ir", "Problem IR", "Data and problem"),
    ("sansqrit.problem.qubo", "QUBO and Ising", "Data and problem"),
    ("sansqrit.data_io", "Data layer", "Data and problem"),
    ("sansqrit.solvers.base", "Solver registry", "Solve"),
    ("sansqrit.solvers.highs", "HiGHS and QP adapters", "Solve"),
    ("sansqrit.solvers.qubo_solvers", "QUBO solvers", "Solve"),
    ("sansqrit.evidence", "Verification, verdicts and evidence", "Verify and decide"),
    ("sansqrit.preflight", "Cost and resource preflight", "Control plane"),
    ("sansqrit.jobs", "Jobs (helpers)", "State and storage"),
    ("sansqrit.jobs.manager", "Job lifecycle", "State and storage"),
    ("sansqrit.jobs.store", "State and artifact stores", "State and storage"),
    ("sansqrit.catalog", "Roadmap catalog", "Control plane"),
    ("sansqrit.security", "Security policies", "Foundations"),
    ("sansqrit.benchmarks", "Benchmarks", "Foundations"),
    ("sansqrit.quantum.circuit_ir", "Circuit IR", "Execution"),
    ("sansqrit.quantum.parameters", "Symbolic parameters", "Execution"),
    ("sansqrit.quantum.simulator", "Reference statevector simulator", "Execution"),
    ("sansqrit.quantum.observables", "Observables", "Execution"),
    ("sansqrit.quantum.primitives", "Sampler and Estimator", "Execution"),
    ("sansqrit.quantum.gradients", "Gradients", "Execution"),
    ("sansqrit.quantum.optimizers", "Optimisers", "Execution"),
    ("sansqrit.quantum.variational", "Variational algorithms and QML", "Execution"),
    ("sansqrit.quantum.textbook", "Circuit-level algorithms", "Execution"),
    ("sansqrit.quantum.qasm_io", "OpenQASM import and export", "Execution"),
    ("sansqrit.quantum.matrices", "Gate matrices", "Execution"),
    # 0.3.x modules kept unchanged (the public API stays compatible)
    ("sansqrit.engine", "Engine (0.3)", "Execution (0.3)"),
    ("sansqrit.circuit", "Legacy Circuit builder (0.3)", "Execution (0.3)"),
    ("sansqrit.algorithms", "Legacy algorithm helpers (0.3, labelled)", "Execution (0.3)"),
    ("sansqrit.dsl", "Sansqrit DSL (0.3)", "Surfaces (0.3)"),
    ("sansqrit.runtime", "DSL runtime functions (0.3)", "Surfaces (0.3)"),
    ("sansqrit.sparse", "Sparse engine (0.3)", "Execution (0.3)"),
    ("sansqrit.sharding", "Sharding (0.3)", "Execution (0.3)"),
    ("sansqrit.mps", "MPS engine (0.3)", "Execution (0.3)"),
    ("sansqrit.stabilizer", "Stabilizer engine (0.3)", "Execution (0.3)"),
    ("sansqrit.density", "Density-matrix engine (0.3)", "Execution (0.3)"),
    ("sansqrit.hierarchical", "Hierarchical tensor engine (0.3)", "Execution (0.3)"),
    ("sansqrit.gpu", "GPU adapters (0.3)", "Execution (0.3)"),
    ("sansqrit.cluster", "Distributed workers (0.3, secured in 2.0)", "Execution (0.3)"),
    ("sansqrit.hybrid", "Hybrid backend (0.3)", "Execution (0.3)"),
    ("sansqrit.planner", "Backend planner (0.3)", "Control plane (0.3)"),
    ("sansqrit.optimizer", "Circuit optimiser (0.3)", "Execution (0.3)"),
    ("sansqrit.lookup", "Lookup tables (0.3)", "Execution (0.3)"),
    ("sansqrit.qec", "Quantum error correction (0.3)", "Execution (0.3)"),
    ("sansqrit.qasm", "QASM export helpers (0.3)", "Execution (0.3)"),
    ("sansqrit.interop", "SDK exporters (0.3)", "Execution (0.3)"),
    ("sansqrit.hardware", "Hardware export (0.3)", "Execution (0.3)"),
    ("sansqrit.verification", "Cross-SDK verification (0.3)", "Verify (0.3)"),
    ("sansqrit.architecture", "Architecture helpers (0.3)", "Foundations (0.3)"),
    ("sansqrit.diagnostics", "Diagnostics (0.3)", "Foundations (0.3)"),
    ("sansqrit.dataset", "AI/ML dataset (0.3)", "Foundations (0.3)"),
    ("sansqrit.scenarios", "Scenario corpus (0.3)", "Foundations (0.3)"),
    ("sansqrit.research", "Research gap matrix (0.3)", "Foundations (0.3)"),
    ("sansqrit.profiler", "Profiler (0.3)", "Foundations (0.3)"),
    ("sansqrit.types", "Core types (0.3)", "Foundations (0.3)"),
    ("sansqrit.gates", "Gate definitions (0.3)", "Execution (0.3)"),
]

EXAMPLES = {
    "sansqrit.registry.run": 'sq.run("optimization.knapsack", values=[6, 5, 4], weights=[3, 2, 2], capacity=4)',
    "sansqrit.registry.search": 'sq.search("routing")',
    "sansqrit.registry.describe": 'sq.describe("finance.portfolio_allocation")',
    "sansqrit.registry.plan": 'print(sq.plan("optimization.maxcut", edges=[(0, 1), (1, 2)]).explain())',
    "sansqrit.registry.get": 'route = sq.get("logistics.vehicle_routing"); route(locations=[(0, 0), (1, 1)], vehicles=1)',
    "sansqrit.registry.generate_code": 'print(sq.generate_code("optimization.knapsack", values=[1, 2], weights=[1, 1], capacity=1))',
    "sansqrit.registry.compare_scenarios": 'sq.compare_scenarios("optimization.knapsack", {"a": {"capacity": 2}, "b": {"capacity": 5}}, base={"values": [3, 4], "weights": [2, 3]})',
    "sansqrit.registry.list_functions": "sq.list_functions()",
    "sansqrit.functions.vehicle_routing": "sq.functions.vehicle_routing(locations=[(0, 0), (2, 1), (1, 3)], demands=[0, 1, 1], vehicles=[2])",
    "sansqrit.functions.staff_rostering": 'sq.functions.staff_rostering(["A", "B", "C"], 3, ["day", "night"], {"day": 1, "night": 1})',
    "sansqrit.functions.job_shop": "sq.functions.job_shop([[(0, 3), (1, 2)], [(1, 2), (0, 1)]])",
    "sansqrit.functions.portfolio_allocation": "sq.functions.portfolio_allocation(expected_returns=[0.1, 0.2], covariance=[[0.1, 0], [0, 0.3]], risk_aversion=2)",
    "sansqrit.functions.optimal_power_flow": 'sq.functions.optimal_power_flow([1, 2], [(1, 2, 0.1, 50)], [{"bus": 1, "pmax": 100, "cost": 10}], {2: 40})',
    "sansqrit.functions.linear_program": "sq.functions.linear_program([3, 5], A_ub=[[1, 0], [0, 2], [3, 2]], b_ub=[4, 12, 18], sense='max')",
    "sansqrit.functions.knapsack": "sq.functions.knapsack([6, 5, 4], [3, 2, 2], 4)",
    "sansqrit.functions.maxcut": "sq.functions.maxcut([(0, 1), (1, 2), (2, 0)])",
    "sansqrit.functions.solve_qubo": "sq.functions.solve_qubo([[-1, 2], [0, -1]])",
    "sansqrit.problem.ir.ProblemIR": 'p = ProblemIR("k", sense="max"); p.add_variable("x", vtype="binary"); p.set_objective({"x": 3})',
    "sansqrit.problem.qubo.QUBO": "QUBO([[-1, 2], [0, -1]]).brute_force()",
    "sansqrit.problem.qubo.maxcut_qubo": "maxcut_qubo(3, [(0, 1), (1, 2)])",
    "sansqrit.data_io.load_table": 'rows = load_table("orders.csv")',
    "sansqrit.data_io.apply_schema": 'rows, report = apply_schema(rows, Schema("orders", [Field("id", "str")]))',
    "sansqrit.data_io.convert_units": 'convert_units(5, "km", "m")  # 5000.0',
    "sansqrit.solvers.highs.solve_highs": "solve_highs(ProblemIR.from_arrays([-1, -2], A_ub=[[1, 1]], b_ub=[4]))",
    "sansqrit.solvers.qubo_solvers.solve_qubo": 'solve_qubo(maxcut_qubo(4, [(0, 1), (1, 2), (2, 3)]), "simulated-annealing")',
    "sansqrit.evidence.evidence_pack": "print(sq.evidence_pack(result))",
    "sansqrit.evidence.save_evidence_pack": 'sq.save_evidence_pack(result, "pack.html")',
    "sansqrit.evidence.replay": "sq.replay(result)",
    "sansqrit.evidence.verdict": 'verdict("qaoa", 15, "highs", 16, "max", primary_is_quantum=True)',
    "sansqrit.preflight.quote": 'sq.quote("aws_braket", "iqm_garnet", shots=1000)',
    "sansqrit.preflight.enforce_budget": "enforce_budget(quote, max_cost=5.0)",
    "sansqrit.jobs.submit": 'sq.jobs.submit("optimization.maxcut", edges=[(0, 1)], idempotency_key="run-1")',
    "sansqrit.jobs.replay": "sq.jobs.replay(job_id)",
    "sansqrit.catalog.search": 'sq.catalog.search("tomography")',
    "sansqrit.catalog.get": 'sq.catalog.get("IND-065")',
    "sansqrit.catalog.require": 'sq.catalog.require("V2-022")',
    "sansqrit.catalog.summary": "sq.catalog.summary()",
    "sansqrit.security.safe_path": 'safe_path("outputs/result.json", write=True)',
    "sansqrit.quantum.circuit_ir.CircuitIR": "CircuitIR(2).h(0).cx(0, 1).probabilities()",
    "sansqrit.quantum.circuit_ir.qft_circuit": "qft_circuit(3).to_qasm2()",
    "sansqrit.quantum.parameters.Parameter": 't = Parameter("theta"); CircuitIR(1).rx(2 * t, 0).bind({"theta": 0.3})',
    "sansqrit.quantum.parameters.parse_expression": 'parse_expression("2*theta + pi/4")',
    "sansqrit.quantum.simulator.StatevectorSimulator": "StatevectorSimulator(seed=1).run(bell_circuit(), shots=1000)",
    "sansqrit.quantum.simulator.equivalent": "equivalent(qft_circuit(3).compose(qft_circuit(3).inverse()), CircuitIR(3))",
    "sansqrit.quantum.observables.PauliSum": 'PauliSum(2, {"ZZ": 1.0, "XI": 0.5}).ground_energy()',
    "sansqrit.quantum.primitives.Estimator": 'Estimator().run(bell_circuit(), PauliSum(2, {"ZZ": 1})).values',
    "sansqrit.quantum.primitives.Sampler": "Sampler(seed=1).run(bell_circuit(), shots=100).counts",
    "sansqrit.quantum.gradients.parameter_shift_gradient": 'parameter_shift_gradient(CircuitIR(1).rx(Parameter("t"), 0), PauliSum(1, {"Z": 1}), [0.7])',
    "sansqrit.quantum.variational.vqe": "vqe(h2_hamiltonian_sto3g(), hardware_efficient_ansatz(2, 1))",
    "sansqrit.quantum.variational.qaoa_maxcut": "qaoa_maxcut(4, [(0, 1), (1, 2), (2, 3), (3, 0)], p=2)",
    "sansqrit.quantum.textbook.grover_search": "grover_search(4, [9]).answer",
    "sansqrit.quantum.textbook.bernstein_vazirani": 'bernstein_vazirani("1011").answer',
    "sansqrit.quantum.textbook.simon": 'simon("110").answer',
    "sansqrit.quantum.textbook.phase_estimation": "phase_estimation(np.diag([1, np.exp(2j * np.pi * 0.25)]), [0, 1], 4).answer",
    "sansqrit.quantum.textbook.teleport_state": "teleport_state([0.6, 0.8j]).answer",
    "sansqrit.quantum.qasm_io.parse_qasm": 'parse_qasm(open("circuit.qasm").read())',
}

STATUS_OVERRIDES = {}


def first_paragraph(doc: str | None, name: str | None = None) -> str:
    if not doc:
        return ""
    if name and doc.strip().startswith(name + "("):
        return ""  # auto-generated dataclass docstring repeats the signature
    doc = inspect.cleandoc(doc)
    para = doc.split("\n\n")[0]
    return " ".join(line.strip() for line in para.splitlines())


def sig(obj) -> str:
    try:
        return str(inspect.signature(obj))
    except (TypeError, ValueError):
        return "(...)"


def status_for(qual: str, obj, module: str) -> str:
    if module == "sansqrit.algorithms":
        from sansqrit.algorithms import ALGORITHM_MATURITY
        name = qual.split(".")[-1]
        base = name
        for suf in ("_toy", "_classical", "_formula", "_grid"):
            if name.endswith(suf):
                base = name[: -len(suf)]
        info = ALGORITHM_MATURITY.get(base)
        if info:
            label = info["maturity"]
            if base != name:
                return f"0.3 kept, {label} (no warning alias)"
            if label in {"toy", "formula", "classical_shortcut", "educational"}:
                return f"0.3 kept, {label}; warns"
            return f"0.3 kept, {label}"
    mat = getattr(obj, "maturity", None)
    if mat is not None and not inspect.isclass(obj):
        return f"available ({getattr(mat, 'value', mat)})"
    if "(0.3" in qual:
        return "0.3 kept"
    return "available"


def collect_module(modname: str):
    import importlib
    mod = importlib.import_module(modname)
    items = []
    for name, obj in sorted(vars(mod).items()):
        if name.startswith("_"):
            continue
        if not (inspect.isfunction(obj) or inspect.isclass(obj)):
            continue
        if getattr(obj, "__module__", None) != modname:
            continue
        qual = f"{modname}.{name}"
        legacy = not modname.startswith(("sansqrit.registry", "sansqrit.functions", "sansqrit.contracts",
                                         "sansqrit.errors", "sansqrit.problem", "sansqrit.data_io", "sansqrit.solvers",
                                         "sansqrit.evidence", "sansqrit.preflight", "sansqrit.jobs", "sansqrit.catalog",
                                         "sansqrit.security", "sansqrit.benchmarks", "sansqrit.quantum"))
        entry = {"name": name, "qualname": qual, "kind": "class" if inspect.isclass(obj) else "function",
                 "signature": sig(obj), "description": first_paragraph(obj.__doc__, name),
                 "status": ("0.3 kept" if legacy else "new in 2.0") if modname != "sansqrit.algorithms" else status_for(qual, obj, modname),
                 "example": EXAMPLES.get(qual, ""), "methods": []}
        if modname == "sansqrit.cluster" and name in {"serve_worker", "start_worker_in_thread", "WorkerClient"}:
            entry["status"] = "0.3 kept, secured in 2.0 (token auth, localhost default)"
        if modname == "sansqrit.runtime" and name in {"read_file", "write_file", "read_json", "write_json", "read_csv", "write_csv"}:
            entry["status"] = "0.3 kept, confined to the workspace in 2.0"
        if modname == "sansqrit.algorithms":
            entry["status"] = status_for(qual, obj, modname)
        if inspect.isclass(obj):
            for mname, m in sorted(vars(obj).items()):
                if mname.startswith("_") and mname not in {"__init__"}:
                    continue
                if isinstance(m, (staticmethod, classmethod)):
                    m = m.__func__
                if isinstance(m, property):
                    entry["methods"].append({"name": mname, "signature": "(property)", "description": first_paragraph(m.fget.__doc__)})
                    continue
                if not inspect.isfunction(m):
                    continue
                if mname == "__init__" and not (m.__doc__):
                    s = sig(m)
                    entry["methods"].append({"name": mname, "signature": s, "description": "constructor"})
                    continue
                entry["methods"].append({"name": mname, "signature": sig(m), "description": first_paragraph(m.__doc__)})
            if not entry["example"]:
                entry["example"] = f"from {modname} import {name}"
        elif not entry["example"]:
            entry["example"] = f"from {modname} import {name}"
        items.append(entry)
    return {"module": modname, "doc": first_paragraph(mod.__doc__), "items": items}


def cli_commands():
    from sansqrit.cli import build_parser
    p = build_parser()
    out = []
    for action in p._actions:
        if isinstance(action, argparse._SubParsersAction):
            helps = {c.dest: c.help for c in action._choices_actions}
            for name, sp in action.choices.items():
                opts = []
                for a in sp._actions:
                    if isinstance(a, argparse._HelpAction):
                        continue
                    if isinstance(a, argparse._SubParsersAction):
                        opts.append({"flags": "{" + ",".join(a.choices) + "}", "help": "subcommand"})
                        continue
                    flags = ", ".join(a.option_strings) if a.option_strings else a.dest
                    opts.append({"flags": flags, "help": a.help or ""})
                new = name in {"search", "describe", "fplan", "solve", "catalog", "counts", "jobs", "convert", "tariffs", "solvers", "benchmark"}
                out.append({"name": name, "help": helps.get(name) or "", "usage": sp.format_usage().replace("usage: ", "").strip(),
                            "options": opts, "status": "new in 2.0" if new else ("0.3 kept, secured in 2.0" if name == "worker" else "0.3 kept")})
    return out


def main(path: str) -> None:
    warnings.simplefilter("ignore")
    from sansqrit.errors import SansqritError
    import sansqrit.errors as E
    manifests = [m.to_dict() for m in sq.registry.REGISTRY.manifests()]
    errors = []
    for name, obj in vars(E).items():
        if inspect.isclass(obj) and issubclass(obj, SansqritError):
            errors.append({"name": name, "code": obj.code, "description": first_paragraph(obj.__doc__),
                           "remediation": getattr(obj, "default_remediation", "")})
    data = {"version": sq.__version__, "counts": sq.catalog.capability_counts(), "catalog": sq.catalog.summary(),
            "manifests": manifests, "modules": [], "cli": cli_commands(), "errors": sorted(errors, key=lambda e: e["code"]),
            "solvers": sq.solvers.list_solvers(),
            "catalog_rows": [{k: r[k] for k in ("id", "feature", "status", "priority", "release", "apis", "note", "kind")}
                             for r in sq.catalog.rows()]}
    for modname, title, layer in MODULES:
        m = collect_module(modname)
        m.update(title=title, layer=layer)
        data["modules"].append(m)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, default=str)
    n = sum(len(m["items"]) for m in data["modules"])
    meth = sum(len(i["methods"]) for m in data["modules"] for i in m["items"])
    print(f"{len(data['modules'])} modules, {n} functions/classes, {meth} methods, {len(data['cli'])} CLI commands, "
          f"{len(manifests)} registered function names")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "function_reference.json")
