"""Passes that share analyses, a compiler from source text that keeps line numbers, and a learned choice of passes.

    result = compile_source(open("bell.sq").read(), device)
    result.where(5)                    # ((7, 'CNOT(q[0], q[1])'),): the source lines of output instruction 5

An analysis is a fact about the program, such as its dependency graph. It is computed once and kept until a pass changes the
program. A pass names the analyses that stay true; with ``check=True`` this promise is tested by computing them again.
"""
from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .compiler_passes import dependency_graph
from .device_profile import DeviceProfile
from .errors import SansqritError, ValidationError, VerificationError
from .quantum.circuit_ir import CircuitIR
from .rewrite_a30 import commute, gate_cost, rewrite_units
from .stack_a24 import DEFAULT, PASSES, StackPass, TargetArtifact, Unit, Work, _digest, compile_stack

Get = Callable[[str], Any]


# ------------------------------------------------------------------ analyses
@dataclass(frozen=True)
class Analysis:
    """``run(work, get)`` returns a value of type ``returns``; it asks for other analyses with ``get(name)`` and lists them in ``needs``."""

    name: str
    returns: type
    run: Callable[[Work, Get], Any]
    needs: tuple[str, ...] = ()


def _counts(w: Work, get: Get) -> dict[str, int]:
    out: dict[str, int] = {}
    for u in w.units:
        out[u.ins.name] = out.get(u.ins.name, 0) + 1
    return dict(sorted(out.items()))


def _interactions(w: Work, get: Get) -> dict[tuple[int, int], int]:
    out: dict[tuple[int, int], int] = {}
    for u in w.units:
        if u.ins.is_gate:
            for a in range(len(u.ins.qubits)):
                for b in range(a):
                    pair = tuple(sorted((u.ins.qubits[a], u.ins.qubits[b])))
                    out[pair] = out.get(pair, 0) + 1
    return dict(sorted(out.items()))


def _levels(w: Work, get: Get) -> tuple[int, ...]:
    out: list[int] = []
    for ps in get("dependencies"):
        out.append(1 + max((out[p] for p in ps), default=0))
    return tuple(out)


def _critical(w: Work, get: Get) -> tuple[int, ...]:
    parents, levels = get("dependencies"), get("levels")
    if not levels:
        return ()
    k = max(range(len(levels)), key=lambda k: (levels[k], -k))
    path = [k]
    while parents[k]:
        k = max(parents[k], key=lambda p: (levels[p], -p))
        path.append(k)
    return tuple(reversed(path))


def _is_clifford(w: Work, get: Get) -> bool:
    from .sampler_a29 import _words
    try:
        for k, u in enumerate(w.units):
            if u.ins.is_gate:
                _words(k, u.ins)
    except SansqritError:
        return False
    return True


ANALYSES = {a.name: a for a in (
    Analysis("counts", dict, _counts),
    Analysis("interactions", dict, _interactions),
    Analysis("dependencies", tuple, lambda w, get: tuple(tuple(ps) for ps in dependency_graph(w.circuit()))),
    Analysis("levels", tuple, _levels, ("dependencies",)),
    Analysis("critical_path", tuple, _critical, ("dependencies", "levels")),
    Analysis("clifford", bool, _is_clifford),
)}


class AnalysisManager:
    """Computes analyses on demand, keeps them, and forgets those that a change of the program made stale."""

    def __init__(self, analyses: Iterable[Analysis] | None = None):
        table = list(ANALYSES.values() if analyses is None else analyses)
        self.table = {a.name: a for a in table}
        if len(self.table) != len(table):
            raise ValidationError("two analyses have the same name")
        for a in table:
            if missing := [n for n in a.needs if n not in self.table]:
                raise ValidationError(f"analysis {a.name} needs {', '.join(missing)}, which does not exist")
        self._cycle()
        self.values: dict[str, Any] = {}
        self.mark: str | None = None
        self.stats = {"computed": 0, "reused": 0, "dropped": 0}

    def _cycle(self) -> None:
        state: dict[str, int] = {}

        def visit(name: str, path: tuple[str, ...]) -> None:
            if state.get(name) == 1:
                raise ValidationError("analyses need each other in a circle: " + " -> ".join((*path[path.index(name):], name)))
            if state.get(name) == 2:
                return
            state[name] = 1
            for n in self.table[name].needs:
                visit(n, (*path, name))
            state[name] = 2
        for name in self.table:
            visit(name, ())

    def get(self, name: str, work: Work) -> Any:
        """The value for the present program. Values are copies, so a caller cannot change what others see."""
        if name not in self.table:
            raise ValidationError(f"unknown analysis {name!r}; choose from {', '.join(sorted(self.table))}")
        mark = _digest(work.circuit())
        if mark != self.mark:
            self.forget(())
            self.mark = mark
        if name in self.values:
            self.stats["reused"] += 1
            return copy.deepcopy(self.values[name])
        a = self.table[name]

        def ask(other: str) -> Any:
            if other not in a.needs:
                raise ValidationError(f"analysis {name} uses {other} without listing it")
            return self.get(other, work)
        value = a.run(work, ask)
        if type(value) is not a.returns:
            raise ValidationError(f"analysis {name} must return {a.returns.__name__}, not {type(value).__name__}")
        if _digest(work.circuit()) != mark:
            raise ValidationError(f"analysis {name} changed the program")
        self.values[name] = value
        self.stats["computed"] += 1
        return copy.deepcopy(value)

    def forget(self, keep: Iterable[str]) -> None:
        """Drop everything except ``keep``. A kept analysis whose basis is dropped is dropped too."""
        keep = {k for k in keep if k in self.values}
        while bad := {k for k in keep if any(n not in keep for n in self.table[k].needs)}:
            keep -= bad
        self.stats["dropped"] += len(self.values) - len(keep)
        self.values = {k: v for k, v in self.values.items() if k in keep}

    def changed(self, work: Work, preserves: Iterable[str], *, who: str = "the pass", check: bool = False) -> None:
        """Tell the manager that a pass has run. ``preserves`` names what the pass promises to have left true."""
        preserves = tuple(preserves)
        if unknown := set(preserves) - set(self.table):
            raise ValidationError(f"{who} preserves unknown analyses {sorted(unknown)}")
        mark = _digest(work.circuit())
        if mark == self.mark:
            return
        self.forget(preserves)
        self.mark = mark
        if check:
            fresh = AnalysisManager(self.table.values())
            for name, value in self.values.items():
                if fresh.get(name, work) != value:
                    raise VerificationError(f"{who} promised to preserve {name} but changed it")


@dataclass(frozen=True)
class SharedPass:
    """A pass that may ask for analyses: ``run(work, get)`` changes ``work.units``."""

    name: str
    run: Callable[[Work, Get], None]
    preserves: tuple[str, ...] = ()


def run_passes(circuit: CircuitIR, passes: Sequence[SharedPass | str], *, manager: AnalysisManager | None = None, check: bool = False) -> tuple[CircuitIR, dict[str, Any]]:
    """Run passes with shared analyses. ``report["source"]`` holds the source instructions of every output instruction."""
    chosen = []
    for p in passes:
        if isinstance(p, str) and p not in SHARED:
            raise ValidationError(f"unknown pass {p!r}; choose from {', '.join(SHARED)}")
        chosen.append(SHARED[p] if isinstance(p, str) else p)
    manager = manager or AnalysisManager()
    work = Work([Unit(i, frozenset([k])) for k, i in enumerate(circuit)], circuit.n_qubits, circuit.n_clbits, circuit.global_phase, None)
    trace = []
    for p in chosen:
        before, stats = len(work.units), dict(manager.stats)
        p.run(work, lambda name: manager.get(name, work))
        lost = set(range(len(circuit))) - {o for u in work.units for o in u.origins} - set(work.removed)
        if lost:
            raise VerificationError(f"pass {p.name} lost track of source instructions {sorted(lost)[:5]}")
        manager.changed(work, p.preserves, who=f"pass {p.name}", check=check)
        trace.append({"pass": p.name, "before": before, "after": len(work.units), "kept": sorted(manager.values), **{k: manager.stats[k] - stats[k] for k in stats}})
    out = work.circuit()
    out.name, out.metadata = circuit.name, dict(circuit.metadata)
    return out, {"trace": trace, "source": [tuple(sorted(u.origins)) for u in work.units], "removed": dict(sorted(work.removed.items())), "analyses": dict(manager.stats)}


# ------------------------------------------------------------------ passes
def _take(work: Work, units: Iterable[tuple[Any, frozenset]], reason: str) -> None:
    old = {o for u in work.units for o in u.origins}
    work.units = [Unit(i, o) for i, o in units]
    for o in old - {o for u in work.units for o in u.origins}:
        work.removed[o] = reason


_CNOTS = {"CNOT": 1, "CZ": 1, "CY": 1, "ECR": 1, "SWAP": 3, "fSWAP": 3, "iSWAP": 2, "DCX": 2, "CSX": 2, "SqrtSWAP": 3, "CH": 1, "MS": 1, "CRx": 2, "CRy": 2, "CRz": 2, "CP": 2, "RXX": 2, "RYY": 2, "RZZ": 2, "RZX": 2, "CU": 2}


def _prices(device: DeviceProfile | None) -> dict[str, float]:
    """A two-qubit gate that the device does not have costs as many entangling gates as it takes to build it, and local gates."""
    return {} if device is None else {g: 10.0 if g in device.basis else 10.0 * k + 2.0 for g, k in _CNOTS.items()}


def _rewrite(work: Work, get: Get | int = 0) -> None:
    units, phase, _ = rewrite_units([(u.ins, u.origins) for u in work.units], cost=gate_cost(_prices(work.device)))
    _take(work, units, "removed by a rewriting rule")
    work.global_phase += phase


def _blocks(work: Work, get: Get | int = 0) -> None:
    """Resynthesise runs of bound gates on two wires when that needs fewer two-qubit gates."""
    from .synthesis_a22 import two_qubit_circuit
    cost, out, open_block = gate_cost(_prices(work.device)), [], {}

    def close(wires) -> None:
        for block in {id(open_block[q]): open_block[q] for q in wires if q in open_block}.values():
            for q in block["wires"]:
                open_block.pop(q, None)
            _flush(block)

    def _flush(block) -> None:
        units = block["units"]
        if sum(len(u.ins.qubits) == 2 for u in units) >= 2:
            a, b = block["wires"]
            c = CircuitIR(2)
            for u in units:
                c.append(u.ins.name, [(a, b).index(q) for q in u.ins.qubits], u.ins.params)
            new = two_qubit_circuit(c.unitary_matrix())
            new = new[0] if isinstance(new, tuple) else new
            if sum(cost(i) for i in new) < sum(cost(u.ins) for u in units) - 1e-9:
                origin = frozenset().union(*(u.origins for u in units))
                work.global_phase += new.global_phase
                for i in new:
                    out.append(Unit(type(i)(i.name, tuple((a, b)[q] for q in i.qubits), i.params), origin))
                return
        out.extend(units)
    lone: dict[int, list[Unit]] = {}
    for u in work.units:
        i = u.ins
        plain = i.is_gate and i.condition is None and i.matrix is None and i.label is None and not i.parameters and len(i.qubits) <= 2
        if plain and len(i.qubits) == 1:
            q = i.qubits[0]
            if q in open_block:
                open_block[q]["units"].append(u)
            else:
                lone.setdefault(q, []).append(u)
        elif plain and i.qubits[0] in open_block and open_block[i.qubits[0]] is open_block.get(i.qubits[1]):
            open_block[i.qubits[0]]["units"].append(u)
        else:
            wires = i.qubits if i.name != "barrier" or i.qubits else range(work.n_qubits)
            close(wires)
            if plain:
                block = {"wires": i.qubits, "units": [*lone.pop(i.qubits[0], []), *lone.pop(i.qubits[1], []), u]}
                open_block[i.qubits[0]] = open_block[i.qubits[1]] = block
            else:
                for q in wires:
                    out.extend(lone.pop(q, []))
                out.append(u)
    close(list(open_block))
    for units in lone.values():
        out.extend(units)
    _take(work, [(u.ins, u.origins) for u in out], "its block is the identity")


SHARED = {p.name: p for p in (
    SharedPass("rewrite", _rewrite),
    SharedPass("blocks", _blocks),
)}
REWRITE = StackPass("rewrite", "dag", _rewrite, breaks=("two_qubit_gates", "connected", "native", "scheduled"))
BLOCKS = StackPass("blocks", "dag", _blocks, breaks=("connected", "native", "scheduled"))


# ------------------------------------------------------------------ from source text to a device, with line numbers
@dataclass(frozen=True)
class SourceArtifact:
    """A compiled program that knows the source line of every instruction."""

    text: str
    lines: tuple[int, ...]
    artifact: TargetArtifact
    file: str = "program.sq"

    @property
    def circuit(self) -> CircuitIR:
        return self.artifact.circuit

    def where(self, index: int) -> tuple[tuple[int, str], ...]:
        """Source lines of output instruction ``index``. Empty for operations that routing added."""
        source = self.text.splitlines()
        return tuple((n, source[n - 1].strip()) for n in sorted({self.lines[k] for k in self.artifact.origins(index)}))

    def became(self, line: int) -> tuple[int, ...]:
        """Output instructions that come from a source line."""
        if type(line) is not int or not 1 <= line <= len(self.text.splitlines()):
            raise ValidationError("the source has no such line")
        return tuple(k for k, o in enumerate(self.artifact.source_map) if any(self.lines[j] == line for j in o))

    def removed(self) -> dict[int, tuple[str, ...]]:
        """Reasons why instructions of a line are not in the output, by line."""
        out: dict[int, set[str]] = {}
        for k, reason in self.artifact.removed.items():
            out.setdefault(self.lines[k], set()).add(reason)
        return {n: tuple(sorted(r)) for n, r in sorted(out.items())}

    def source_map(self) -> dict[str, Any]:
        return {"schema": "sansqrit.source-map/1", "file": self.file, "source_sha256": sha256(self.text.encode()).hexdigest(), "circuit_sha256": _digest(self.circuit),
                "lines": [[n for n, _ in self.where(k)] for k in range(len(self.circuit))], "removed": {str(n): list(r) for n, r in self.removed().items()}}

    def listing(self) -> str:
        """The output, one instruction per line, with the source lines beside it."""
        rows = []
        for k, i in enumerate(self.circuit):
            params = "(" + ", ".join(f"{p:.6g}" if isinstance(p, float) else str(p) for p in i.params) + ")" if i.params else ""
            left = f"{k:4d}  {i.name}{params} {', '.join(map(str, i.qubits))}"
            rows.append(f"{left:44s} # " + ("; ".join(f"line {n}: {t}" for n, t in self.where(k)) or "added by the compiler"))
        return "\n".join(rows)


def compile_source(text: str, device: DeviceProfile | None = None, *, file: str = "program.sq", optimize: bool = True, seed: int = 0) -> SourceArtifact:
    """Compile a static ``.sq`` program. Errors carry the line of the source in ``details["line"]``."""
    from .compiler_a12 import parse_native
    lines: list[int] = []
    circuit = parse_native(text, lines=lines)
    if len(lines) != len(circuit):
        raise VerificationError("the reader lost the line of an instruction")
    passes = ((REWRITE, BLOCKS, REWRITE) if optimize else ()) + (DEFAULT if device is not None else ("two_qubit", "cancel") if optimize else ())
    return SourceArtifact(text, tuple(lines), compile_stack(circuit, device, passes=passes, seed=seed), file)


# ------------------------------------------------------------------ learned choice of passes
RECIPES: dict[str, tuple[StackPass, ...]] = {
    "default": (), "rewrite": (REWRITE,), "blocks": (BLOCKS,), "rewrite, blocks": (REWRITE, BLOCKS), "blocks, rewrite": (BLOCKS, REWRITE),
    "rewrite, blocks, rewrite": (REWRITE, BLOCKS, REWRITE)}


def expected_loss(circuit: CircuitIR, device: DeviceProfile) -> float:
    """Minus the logarithm of the chance that no gate fails, from the error rate the device states for each gate."""
    if missing := {i.name for i in circuit if i.is_gate} - set(device.gate_errors):
        raise ValidationError(f"{device.name} states no error rate for {', '.join(sorted(missing))}")
    return -sum(math.log1p(-min(device.gate_errors[i.name], 1 - 1e-12)) for i in circuit if i.is_gate)


def circuit_features(circuit: CircuitIR, device: DeviceProfile) -> np.ndarray:
    """Eleven numbers that describe how a circuit and a device fit together; none of them needs a compilation."""
    gates = [i for i in circuit if i.is_gate]
    n, total = circuit.n_qubits, max(1, len(gates))
    share = lambda test: sum(map(test, gates)) / total
    pairs = {frozenset(i.qubits) for i in gates if len(i.qubits) == 2}
    near = {frozenset(e) for e in device.coupling}
    same = sum(a.qubits == b.qubits for a, b in zip(gates, gates[1:])) / total
    free = sum(commute(a, b) for a, b in list(zip(gates, gates[1:]))[:200]) / min(total, 200)
    return np.array([1.0, math.log(total), n / 10, share(lambda i: len(i.qubits) == 2), share(lambda i: len(i.qubits) > 2), share(lambda i: i.name in {"T", "Tdg"}), share(lambda i: bool(i.params)),
                     len(pairs) / max(1, n * (n - 1) / 2), len(near) / device.qubits, len(pairs - near) / max(1, len(pairs)), same + free])


class PassChooser:
    """Learns from compiled examples which recipe suits which circuit and device. The choice is a linear rule and reproducible."""

    def __init__(self, recipes: Mapping[str, Sequence[StackPass]] | None = None, *, seeds: Sequence[int] = (0,)):
        self.recipes, self.seeds = dict(RECIPES if recipes is None else recipes), tuple(seeds)
        if "default" not in self.recipes or len(self.recipes) < 2 or not self.seeds:
            raise ValidationError("give at least two recipes, one of them called default, and a seed")
        self.weights: np.ndarray | None = None
        self.fixed = "default"

    def compile(self, circuit: CircuitIR, device: DeviceProfile, recipe: str | None = None, *, seed: int | None = None) -> TargetArtifact:
        name = self.choose(circuit, device) if recipe is None else recipe
        if name not in self.recipes:
            raise ValidationError(f"unknown recipe {name!r}")
        return compile_stack(circuit, device, passes=(*self.recipes[name], *DEFAULT), seed=self.seeds[0] if seed is None else seed)

    def measure(self, circuit: CircuitIR, device: DeviceProfile) -> dict[str, dict[str, float]]:
        """Compile with every recipe. The loss is the mean over the seeds."""
        out = {}
        for name in self.recipes:
            start, done = time.perf_counter(), [self.compile(circuit, device, name, seed=s) for s in self.seeds]
            seconds = (time.perf_counter() - start) / len(self.seeds)
            out[name] = {"loss": float(np.mean([expected_loss(a.circuit, device) for a in done])), "seconds": seconds,
                         "two_qubit_gates": float(np.mean([sum(i.is_gate and len(i.qubits) == 2 for i in a.circuit) for a in done]))}
        return out

    def learn(self, examples: Sequence[tuple[CircuitIR, DeviceProfile]], *, ridge: float = 0.1) -> "PassChooser":
        """Fit the loss of each recipe relative to the default one."""
        if len(examples) < 4 or not ridge > 0:
            raise ValidationError("learning needs at least four examples")
        x = np.array([circuit_features(c, d) for c, d in examples])
        rows = [self.measure(c, d) for c, d in examples]
        y = np.array([[math.log((r[name]["loss"] + 1e-9) / (r["default"]["loss"] + 1e-9)) for name in self.recipes] for r in rows])
        self.weights = np.linalg.solve(x.T @ x + ridge * np.eye(x.shape[1]), x.T @ y)
        self.fixed = list(self.recipes)[int(np.argmin(y.mean(0)))]
        return self

    def choose(self, circuit: CircuitIR, device: DeviceProfile) -> str:
        if self.weights is None:
            raise ValidationError("call learn first")
        return list(self.recipes)[int(np.argmin(circuit_features(circuit, device) @ self.weights))]

    def study(self, examples: Sequence[tuple[CircuitIR, DeviceProfile]]) -> dict[str, Any]:
        """Compare on examples that were not used for learning: the default, the best single recipe, the learned choice and trying all."""
        rows = []
        for c, d in examples:
            start = time.perf_counter()
            name = self.choose(c, d)
            thinking, m = time.perf_counter() - start, self.measure(c, d)
            best = min(m, key=lambda k: m[k]["loss"])
            rows.append({"circuit": c.name, "device": d.name, "chosen": name, "best": best, "default": m["default"], "fixed": m[self.fixed], "learned": {**m[name], "seconds": m[name]["seconds"] + thinking},
                         "all": {**m[best], "seconds": sum(v["seconds"] for v in m.values())}})
        total = {k: {"loss": sum(r[k]["loss"] for r in rows), "seconds": sum(r[k]["seconds"] for r in rows), "two_qubit_gates": sum(r[k]["two_qubit_gates"] for r in rows)} for k in ("default", "fixed", "learned", "all")}
        return {"rows": rows, "total": total, "fixed_recipe": self.fixed, "right": sum(r["learned"]["loss"] <= r["all"]["loss"] + 1e-12 for r in rows) / len(rows)}

    def to_json(self) -> str:
        if self.weights is None:
            raise ValidationError("call learn first")
        return json.dumps({"schema": "sansqrit.pass-chooser/1", "recipes": list(self.recipes), "seeds": self.seeds, "fixed": self.fixed, "weights": self.weights.tolist()}, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "PassChooser":
        try:
            d = json.loads(text)
            if d["schema"] != "sansqrit.pass-chooser/1" or set(d["recipes"]) - set(RECIPES):
                raise ValueError("other recipes")
            out = cls({k: RECIPES[k] for k in d["recipes"]}, seeds=d["seeds"])
            out.weights, out.fixed = np.array(d["weights"], dtype=float), d["fixed"]
            if out.weights.shape != (11, len(out.recipes)) or not np.isfinite(out.weights).all() or out.fixed not in out.recipes:
                raise ValueError("wrong numbers")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValidationError(f"not a stored chooser: {exc}") from exc
        return out


__all__ = ["Analysis", "AnalysisManager", "ANALYSES", "SharedPass", "SHARED", "run_passes", "SourceArtifact", "compile_source", "RECIPES", "expected_loss", "circuit_features", "PassChooser"]
