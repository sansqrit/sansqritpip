"""2.0 platform CLI commands: search, describe, fplan, solve, catalog, counts, jobs, convert, tariffs, solvers, benchmark."""
from __future__ import annotations

import argparse
import json


def _load_inputs(path: str | None, pairs: list[str] | None) -> dict:
    data: dict = {}
    if path and path.lstrip().startswith("{"):  # inline JSON, as the --input help says
        try:
            data = json.loads(path)
        except json.JSONDecodeError as exc:
            from .errors import ValidationError
            raise ValidationError(f"--input is not valid JSON: {exc}") from None
        path = None
    if path:
        from .security import safe_path
        p = safe_path(path)
        if p.suffix.lower() == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
        else:
            data = {"data": str(p)}
    for kv in pairs or []:
        k, _, v = kv.partition("=")
        try:
            data[k] = json.loads(v)
        except json.JSONDecodeError:
            data[k] = v
    return data


def cmd_search(args: argparse.Namespace) -> int:
    from .registry import search
    for r in search(args.query or "", domain=args.domain, available_only=args.available, limit=args.limit):
        flag = "" if r["available"] else "  [not available]"
        print(f"{r['name']:45s} {r['maturity']:13s} {r['title']}{flag}")
    if args.catalog:
        from . import catalog
        print("\nRoadmap rows:")
        for r in catalog.search(args.query or "", limit=args.limit):
            print(f"{r['id']:9s} {r['status']:15s} {r['priority'] or '-':3s} {r['feature'][:80]}")
    return 0


def cmd_describe(args: argparse.Namespace) -> int:
    from .registry import describe
    print(json.dumps(describe(args.name), indent=2, sort_keys=True, default=str))
    return 0


def cmd_fplan(args: argparse.Namespace) -> int:
    from .registry import plan
    print(plan(args.name, _load_inputs(args.input, args.set), mode=args.mode, solver=args.solver).explain())
    return 0


def cmd_solve(args: argparse.Namespace) -> int:
    from .evidence import save_evidence_pack
    from .registry import run
    r = run(args.name, _load_inputs(args.input, args.set), mode=args.mode, solver=args.solver, seed=args.seed,
            time_limit=args.time_limit, max_cost=args.max_cost, compare_quantum=args.compare_quantum,
            allow_fallback=args.allow_fallback, store=args.store)
    if args.json:
        print(r.to_json())
    else:
        print(r.summary())
        if r.quantum:
            print(f"  quantum comparison: {r.quantum.get('verdict') or r.quantum.get('skipped')}")
        if r.job_id:
            print(f"  job id: {r.job_id}")
    if args.evidence:
        print(f"evidence pack written to {save_evidence_pack(r, args.evidence)}")
    if args.output:
        from .security import safe_path
        safe_path(args.output, write=True).write_text(r.to_json(), encoding="utf-8")
    return 0 if r.feasible is not False else 2


def cmd_catalog(args: argparse.Namespace) -> int:
    from . import catalog
    if args.export:
        print(f"catalog written to {catalog.export(args.export)}")
        return 0
    if args.id:
        print(json.dumps(catalog.get(args.id), indent=2, default=str))
        return 0
    if args.query or args.status or args.priority:
        rows = (catalog.search(args.query, limit=args.limit, status=args.status) if args.query
                else catalog.rows(status=args.status, priority=args.priority)[: args.limit])
        for r in rows:
            print(f"{r['id']:9s} {r['status']:15s} {r.get('priority') or '-':3s} {r['feature'][:90]}")
        return 0
    print(json.dumps(catalog.summary(), indent=2))
    return 0


def cmd_counts(args: argparse.Namespace) -> int:
    from .catalog import capability_counts
    text = json.dumps(capability_counts(), indent=2, sort_keys=True)
    if args.output:
        from .security import safe_path
        safe_path(args.output, write=True).write_text(text, encoding="utf-8")
    print(text)
    return 0


def cmd_jobs(args: argparse.Namespace) -> int:
    from . import jobs
    if args.action == "list":
        for j in jobs.list_jobs(limit=args.limit):
            print(f"{j['id']}  {j['state']:18s} {j['function']:40s} {j['created_at']}")
        return 0
    if not args.job_id:
        raise SystemExit("this action needs a job id")
    if args.action == "show":
        j = jobs.get(args.job_id)
        print(json.dumps({"id": j.id, "function": j.function, "state": j.state.value, "history": j.history,
                          "error": j.error, "objective": (j.result or {}).get("objective")}, indent=2, default=str))
    elif args.action == "replay":
        print(json.dumps(jobs.replay(args.job_id), indent=2, default=str))
    elif args.action == "cancel":
        print(jobs.cancel(args.job_id).state.value)
    return 0


def cmd_convert(args: argparse.Namespace) -> int:
    from .quantum import CircuitIR
    from .security import safe_path
    src = safe_path(args.source).read_text(encoding="utf-8")
    circ = CircuitIR.from_json(src) if args.source.endswith((".sqir", ".json")) else CircuitIR.from_qasm(src)
    if args.target.endswith((".sqir", ".json")):
        text = circ.to_json()
    elif args.qasm_version == "2":
        text = circ.to_qasm2()
    else:
        text = circ.to_qasm3()
    safe_path(args.target, write=True).write_text(text, encoding="utf-8")
    print(f"wrote {args.target} ({circ.n_qubits} qubits, {len(circ)} instructions)")
    return 0


def cmd_tariffs(args: argparse.Namespace) -> int:
    from .preflight import list_tariffs, quote
    if args.provider:
        q = quote(args.provider, args.device, shots=args.shots, tasks=args.tasks, minutes=args.minutes)
        print(f"{q.amount:.4f} {q.currency}  ({q.basis}; tariff read {q.tariff_date}, {q.tariff_source})")
        return 0
    for t in list_tariffs():
        terms = {k: v for k, v in t.items() if k not in {"provider", "device", "read", "source"}}
        print(f"{t['provider']:14s} {t['device']:18s} {terms}  (read {t['read']})")
    return 0


def cmd_solvers(args: argparse.Namespace) -> int:
    from .solvers import list_solvers
    for s in list_solvers():
        state = "available" if s["available"] else f"missing ({s['extra'] or ','.join(s['requires'])})"
        print(f"{s['name']:24s} {state:22s} {s['description']}")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from .benchmarks import run_suite
    print(json.dumps(run_suite(repeat=args.repeat), indent=2, default=str))
    return 0


def cmd_workbook(args: argparse.Namespace) -> int:
    from .business_wizard import create_template,run_workbook
    from .security import safe_path
    from .errors import ValidationError
    if args.action=="template":
        if not args.function:raise ValidationError("--function required for workbook template")
        print(create_template(args.function,safe_path(args.path,write=True)))
    else:
        result=run_workbook(safe_path(args.path),dry_run=args.action=="plan")
        print(result.explain() if args.action=="plan" else result.summary())
    return 0


def add_v2_commands(sub) -> None:
    from .ibm_desk_a32 import add_ibm_command
    add_ibm_command(sub)
    wb=sub.add_parser("workbook",help="create, plan, or run a literal JSON-cell XLSX request")
    wb.add_argument("action",choices=["template","plan","run"])
    wb.add_argument("path")
    wb.add_argument("--function")
    wb.set_defaults(func=cmd_workbook)
    s = sub.add_parser("search", help="search registered functions (and roadmap rows with --catalog)")
    s.add_argument("query", nargs="?", default="")
    s.add_argument("--domain")
    s.add_argument("--available", action="store_true")
    s.add_argument("--limit", type=int, default=20)
    s.add_argument("--catalog", action="store_true", help="also search the unified register rows")
    s.set_defaults(func=cmd_search)
    s = sub.add_parser("describe", help="show a function manifest")
    s.add_argument("name")
    s.set_defaults(func=cmd_describe)
    for nm, fn, hlp in (("fplan", cmd_fplan, "dry-run a decision function: solver, mode, resources, cost"),
                        ("solve", cmd_solve, "run a decision function and print the verified result")):
        s = sub.add_parser(nm, help=hlp)
        s.add_argument("name")
        s.add_argument("--input", "-i", help="JSON inputs or a data file (xlsx/csv/json)")
        s.add_argument("--set", action="append", help="key=value (value parsed as JSON when possible)")
        s.add_argument("--mode", default="auto")
        s.add_argument("--solver")
        if nm == "solve":
            s.add_argument("--seed", type=int)
            s.add_argument("--time-limit", type=float)
            s.add_argument("--max-cost", type=float, default=0.0)
            s.add_argument("--compare-quantum", action="store_true")
            s.add_argument("--allow-fallback", action="store_true")
            s.add_argument("--store", action="store_true", help="record the job in the local state store")
            s.add_argument("--json", action="store_true")
            s.add_argument("--evidence", help="write an evidence pack (.md, .html or .json)")
            s.add_argument("--output", "-o", help="write the full result JSON")
        s.set_defaults(func=fn)
    s = sub.add_parser("catalog", help="roadmap catalog: summary, search, one row, or export")
    s.add_argument("query", nargs="?")
    s.add_argument("--id")
    s.add_argument("--status")
    s.add_argument("--priority")
    s.add_argument("--limit", type=int, default=50)
    s.add_argument("--export", help="write CSV, JSON or XLSX")
    s.set_defaults(func=cmd_catalog)
    s = sub.add_parser("counts", help="capability counts computed from the code (for README and website)")
    s.add_argument("--output", "-o")
    s.set_defaults(func=cmd_counts)
    s = sub.add_parser("jobs", help="list, show, replay or cancel stored jobs")
    s.add_argument("action", choices=["list", "show", "replay", "cancel"])
    s.add_argument("job_id", nargs="?")
    s.add_argument("--limit", type=int, default=20)
    s.set_defaults(func=cmd_jobs)
    s = sub.add_parser("convert", help="convert circuits between OpenQASM 2/3 and Sansqrit IR (.sqir)")
    s.add_argument("source")
    s.add_argument("target")
    s.add_argument("--qasm-version", default="3", choices=["2", "3"])
    s.set_defaults(func=cmd_convert)
    s = sub.add_parser("tariffs", help="list the dated provider tariff table or quote a run")
    s.add_argument("--provider")
    s.add_argument("--device")
    s.add_argument("--shots", type=int, default=1000)
    s.add_argument("--tasks", type=int, default=1)
    s.add_argument("--minutes", type=float)
    s.set_defaults(func=cmd_tariffs)
    s = sub.add_parser("solvers", help="list solver adapters and whether they are installed")
    s.set_defaults(func=cmd_solvers)
    s = sub.add_parser("benchmark", help="run the small reproducible benchmark suite")
    s.add_argument("--repeat", type=int, default=3)
    s.set_defaults(func=cmd_benchmark)
