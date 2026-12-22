"""Command line interface for Sansqrit."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .dsl import run_file, translate
from .engine import QuantumEngine
from .runtime import last_engine


def cmd_run(args: argparse.Namespace) -> int:
    if args.isolated:
        from .isolation_a22 import run_isolated
        text = Path(args.file).read_text(encoding="utf-8")
        print(run_isolated(text, seconds=args.seconds, memory_bytes=args.memory_mb << 20, name=args.file)["output"], end="")
        return 0
    run_file(args.file)
    return 0


def cmd_translate(args: argparse.Namespace) -> int:
    text = Path(args.file).read_text(encoding="utf-8")
    print(translate(text, filename=args.file))
    return 0


def cmd_qasm(args: argparse.Namespace) -> int:
    env = run_file(args.file)
    engine = env.get("__engine__") if isinstance(env.get("__engine__"), QuantumEngine) else last_engine()
    if not isinstance(engine, QuantumEngine):
        raise SystemExit("no simulate block found; cannot export QASM")
    qasm = engine.export_qasm3() if args.version == "3" else engine.export_qasm2()
    if args.output:
        Path(args.output).write_text(qasm, encoding="utf-8")
    else:
        print(qasm)
    return 0


def cmd_examples(args: argparse.Namespace) -> int:
    print("Examples are included in the source distribution under examples/.")
    print("Try: sansqrit run examples/001_bell_state.sq")
    return 0

def cmd_worker(args: argparse.Namespace) -> int:
    from .cluster import serve_worker
    print(f"Starting Sansqrit shard worker on {args.host}:{args.port}" + (" (token auth)" if args.token else ""))
    serve_worker(args.host, args.port, token=args.token, allow_insecure=args.allow_insecure)
    return 0

def cmd_verify(args: argparse.Namespace) -> int:
    # Run the DSL, then verify the captured circuit against installed SDKs when possible.
    env = run_file(args.file)
    engine = env.get("__engine__") or last_engine()
    if engine is None or not hasattr(engine, "history"):
        raise SystemExit("no simulate block found; cannot verify")
    from .circuit import Circuit
    from .verification import verify_all_available
    circuit = Circuit(engine.n_qubits, list(engine.history))
    for result in verify_all_available(circuit):
        status = "PASS" if result.passed else "SKIP/FAIL"
        print(f"{status} {result.backend}: max_delta={result.max_delta} {result.details}")
    return 0



def cmd_doctor(args: argparse.Namespace) -> int:
    from .diagnostics import doctor_text
    print(doctor_text())
    return 0

def cmd_backends(args: argparse.Namespace) -> int:
    from .diagnostics import backends
    for b in backends():
        status = "available" if b.available else f"missing; {b.install_hint}"
        print(f"{b.name}: {status} — {b.purpose}")
    return 0

def cmd_estimate(args: argparse.Namespace) -> int:
    import json
    from .diagnostics import estimate
    print(json.dumps(estimate(args.qubits), indent=2, sort_keys=True))
    return 0

def cmd_architecture(args: argparse.Namespace) -> int:
    from .architecture import execution_flow_mermaid, architecture_layers, explain_120_qubits_dense
    print("# Sansqrit execution architecture")
    print(execution_flow_mermaid())
    print("\n# 120-qubit dense note")
    print(explain_120_qubits_dense())
    print("\n# Layers")
    for layer in architecture_layers():
        print(f"- {layer['layer']}: {layer['purpose']}")
    return 0

def cmd_troubleshoot(args: argparse.Namespace) -> int:
    from .diagnostics import troubleshoot
    for item in troubleshoot(args.topic):
        print(f"Symptom: {item['symptom']}\nCause: {item['cause']}\nFix: {item['fix']}\n")
    return 0

def cmd_hardware(args: argparse.Namespace) -> int:
    from .hardware import hardware_targets
    for t in hardware_targets():
        print(f"{t['provider']}: {', '.join(t['export_modes'])} — {t['notes']} ({t['install_hint']})")
    return 0


def cmd_dataset(args: argparse.Namespace) -> int:
    import json
    from .dataset import dataset_info, available_splits, sample_records, export_dataset
    if args.dataset_command == "info":
        print(json.dumps(dataset_info(), indent=2, sort_keys=True))
    elif args.dataset_command == "splits":
        for split in available_splits():
            print(split)
    elif args.dataset_command == "sample":
        for record in sample_records(args.split, args.n):
            print(json.dumps(record, ensure_ascii=False, sort_keys=True))
    elif args.dataset_command == "export":
        summary = export_dataset(args.output, splits=args.splits, limit=args.limit)
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        raise SystemExit("dataset command required")
    return 0


def cmd_scenarios(args: argparse.Namespace) -> int:
    import json
    from .scenarios import scenario_info, sample_scenarios, export_scenarios
    if args.scenario_command == "info":
        print(json.dumps(scenario_info(), indent=2, sort_keys=True))
    elif args.scenario_command == "sample":
        for record in sample_scenarios(args.n, domain=args.domain):
            print(json.dumps(record, ensure_ascii=False, sort_keys=True))
    elif args.scenario_command == "export":
        print(json.dumps(export_scenarios(args.output, limit=args.limit, domain=args.domain), indent=2, sort_keys=True))
    else:
        raise SystemExit("scenarios command required")
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    import json
    from .dsl import run_file
    from .runtime import last_engine
    from .planner import analyze_operations
    run_file(args.file)
    e = last_engine()
    if e is None or not hasattr(e, "history"):
        raise SystemExit("no circuit history found")
    plan = analyze_operations(e.n_qubits, list(e.history), distributed_workers=args.distributed_workers, available_gpu=args.gpu)
    if args.json:
        print(json.dumps(plan.to_dict(), indent=2, sort_keys=True))
    else:
        print(plan.explain())
    return 0


def cmd_gpu(args: argparse.Namespace) -> int:
    import json
    from .gpu import gpu_capabilities, estimate_gpu_statevector_memory, CuQuantumAdapter
    data = gpu_capabilities()
    if args.qubits is not None:
        data["memory"] = estimate_gpu_statevector_memory(args.qubits)
        data["cuquantum_recommendation"] = CuQuantumAdapter().recommendation(args.qubits, args.type)
    print(json.dumps(data, indent=2, sort_keys=True))
    return 0


def cmd_distributed_info(args: argparse.Namespace) -> int:
    import json
    from .cluster import distributed_capabilities
    print(json.dumps(distributed_capabilities(), indent=2, sort_keys=True))
    return 0


def cmd_qec_plan(args: argparse.Namespace) -> int:
    import json
    from .qec import qec_threshold_sweep_template, logical_resource_estimate
    if args.mode == "threshold":
        print(json.dumps(qec_threshold_sweep_template(), indent=2, sort_keys=True))
    else:
        print(json.dumps(logical_resource_estimate(args.logical_qubits, args.logical_depth, code_distance=args.distance, factories=args.factories), indent=2, sort_keys=True))
    return 0

def cmd_compile_ir(args):
    import json
    from .compiler import compile_circuit, CompilerTarget
    c=compile_circuit(Path(args.file).read_text(encoding="utf-8"),fuse=args.fuse,verify=args.verify)
    result=c.export(args.format)
    if args.output:Path(args.output).write_text(result,encoding="utf-8")
    else:print(result)
    if args.trace:Path(args.trace).write_text(json.dumps({"source_digest":c.source_digest,"passes":c.passes,"verification":c.verification},indent=2),encoding="utf-8")
    return 0


def cmd_emulate_ir(args):
    import json
    from .compiler import decompile
    from .emulator import Emulator
    r=Emulator().run(decompile(Path(args.file).read_text(encoding="utf-8")),backend=args.backend,shots=args.shots,seed=args.seed)
    print(json.dumps({"counts":r.counts,"backend":r.backend,"exact":r.exact,"metadata":r.metadata},indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sansqrit", description="Sansqrit quantum DSL")
    p.add_argument("--version", action="version", version=f"sansqrit {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run a .sq program")
    run.add_argument("--isolated", action="store_true", help="run in a restricted process without files, network or your environment")
    run.add_argument("--seconds", type=float, default=20.0, help="time limit with --isolated")
    run.add_argument("--memory-mb", type=int, default=1024, help="memory limit with --isolated")
    run.add_argument("file")
    run.set_defaults(func=cmd_run)
    tr = sub.add_parser("translate", help="print translated Python")
    tr.add_argument("file")
    tr.set_defaults(func=cmd_translate)
    qasm = sub.add_parser("qasm", help="run a .sq program and export its circuit")
    qasm.add_argument("file")
    qasm.add_argument("-o", "--output")
    qasm.add_argument("--version", choices=["2", "3"], default="3")
    qasm.set_defaults(func=cmd_qasm)
    ex = sub.add_parser("examples", help="show example information")
    ex.set_defaults(func=cmd_examples)
    worker = sub.add_parser("worker", help="start a TCP distributed sparse shard worker")
    worker.add_argument("--host", default="127.0.0.1", help="interface to bind (default localhost only)")
    worker.add_argument("--port", type=int, default=8765)
    worker.add_argument("--token", default=None, help="shared secret; defaults to SANSQRIT_WORKER_TOKEN")
    worker.add_argument("--allow-insecure", action="store_true", help="allow a non-local bind without a token (not recommended)")
    worker.set_defaults(func=cmd_worker)
    verify = sub.add_parser("verify", help="cross-check a .sq circuit against installed quantum SDKs")
    verify.add_argument("file")
    verify.set_defaults(func=cmd_verify)
    doctor = sub.add_parser("doctor", help="show environment, lookup data and optional backend availability")
    doctor.set_defaults(func=cmd_doctor)
    backs = sub.add_parser("backends", help="list simulator and interoperability backends")
    backs.set_defaults(func=cmd_backends)
    estimate = sub.add_parser("estimate", help="estimate dense memory and recommend large-qubit strategies")
    estimate.add_argument("qubits", type=int)
    estimate.set_defaults(func=cmd_estimate)
    arch = sub.add_parser("architecture", help="print the Sansqrit execution flow and architecture layers")
    arch.set_defaults(func=cmd_architecture)
    trouble = sub.add_parser("troubleshoot", help="show troubleshooting guidance")
    trouble.add_argument("topic", nargs="?", default=None)
    trouble.set_defaults(func=cmd_troubleshoot)
    hardware = sub.add_parser("hardware", help="list hardware export targets")
    hardware.set_defaults(func=cmd_hardware)

    plan = sub.add_parser("plan", help="run a .sq file and explain the adaptive backend choice")
    plan.add_argument("file")
    plan.add_argument("--distributed-workers", type=int, default=0)
    plan.add_argument("--gpu", action="store_true")
    plan.add_argument("--json", action="store_true")
    plan.set_defaults(func=cmd_plan)

    gpu = sub.add_parser("gpu", help="show GPU/cuQuantum capability and memory estimates")
    gpu.add_argument("--qubits", type=int)
    gpu.add_argument("--type", default="auto", choices=["auto", "dense", "mps", "tensor", "density", "noise", "low_entanglement"])
    gpu.set_defaults(func=cmd_gpu)

    dist = sub.add_parser("distributed", help="show production distributed execution capabilities")
    dist.set_defaults(func=cmd_distributed_info)

    qecplan = sub.add_parser("qec-plan", help="print QEC threshold/resource planning helpers")
    qecplan.add_argument("--mode", choices=["threshold", "resource"], default="resource")
    qecplan.add_argument("--logical-qubits", type=int, default=100)
    qecplan.add_argument("--logical-depth", type=int, default=1000)
    qecplan.add_argument("--distance", type=int, default=3)
    qecplan.add_argument("--factories", type=int, default=0)
    qecplan.set_defaults(func=cmd_qec_plan)

    scenarios = sub.add_parser("scenarios", help="inspect/export the 500-record real-world Sansqrit scenario corpus")
    ssub = scenarios.add_subparsers(dest="scenario_command", required=True)
    sinfo = ssub.add_parser("info", help="print scenario corpus metadata")
    sinfo.set_defaults(func=cmd_scenarios)
    ssample = ssub.add_parser("sample", help="print scenario records")
    ssample.add_argument("-n", type=int, default=3)
    ssample.add_argument("--domain")
    ssample.set_defaults(func=cmd_scenarios)
    sexport = ssub.add_parser("export", help="export scenario records as JSONL")
    sexport.add_argument("--output", required=True)
    sexport.add_argument("--limit", type=int)
    sexport.add_argument("--domain")
    sexport.set_defaults(func=cmd_scenarios)
    dataset = sub.add_parser("dataset", help="inspect or export the packaged AI/ML training dataset")
    dsub = dataset.add_subparsers(dest="dataset_command", required=True)
    dinfo = dsub.add_parser("info", help="print dataset manifest")
    dinfo.set_defaults(func=cmd_dataset)
    dsplits = dsub.add_parser("splits", help="list packaged dataset splits")
    dsplits.set_defaults(func=cmd_dataset)
    dsample = dsub.add_parser("sample", help="print JSON records from a split")
    dsample.add_argument("--split", default="sft_train", choices=["sft_train", "sft_eval", "preference", "real_world_scenarios"])
    dsample.add_argument("-n", type=int, default=3)
    dsample.set_defaults(func=cmd_dataset)
    dexport = dsub.add_parser("export", help="export packaged gzip JSONL splits as plain JSONL files")
    dexport.add_argument("--output", required=True)
    dexport.add_argument("--splits", nargs="*", choices=["sft_train", "sft_eval", "preference", "real_world_scenarios"])
    dexport.add_argument("--limit", type=int)
    dexport.set_defaults(func=cmd_dataset)
    comp=sub.add_parser("compile-ir",help="compile SQIR/OpenQASM with a pass trace")
    comp.add_argument("file");comp.add_argument("--format",choices=["sqir","qasm2","qasm3"],default="sqir")
    comp.add_argument("--fuse",action="store_true");comp.add_argument("--verify",action="store_true")
    comp.add_argument("-o","--output");comp.add_argument("--trace");comp.set_defaults(func=cmd_compile_ir)
    em=sub.add_parser("emulate-ir",help="execute SQIR/OpenQASM with the matrix core")
    em.add_argument("file");em.add_argument("--backend",choices=["auto","sparse","dense","mps","stabilizer","product"],default="auto")
    em.add_argument("--shots",type=int,default=1024);em.add_argument("--seed",type=int);em.set_defaults(func=cmd_emulate_ir)
    from .cli_v2 import add_v2_commands
    add_v2_commands(sub)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:  # noqa: BLE001 CLI display
        code = getattr(exc, "code", None)
        hint = getattr(exc, "remediation", "")
        print(f"sansqrit: error{' ' + code if code else ''}: {exc}" + (f"\n  hint: {hint}" if hint else ""), file=sys.stderr)
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
