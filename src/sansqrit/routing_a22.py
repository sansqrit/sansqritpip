"""Bidirectional heuristic routing, swap networks, schedules, dynamical decoupling and Pauli twirling.

Routing follows SABRE (Li, Ding, Xie, arXiv:1809.02573): a front layer, a weighted look-ahead set, a decay term
that favours disjoint SWAPs, and passes over the reversed circuit to improve the first layout.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR


def _device(width, edges, errors):
    pairs = {tuple(sorted(map(int, e))) for e in edges}
    if any(a == b or a < 0 or b >= width for a, b in pairs):
        raise ValidationError("invalid device edge")
    cost = np.full((width, width), math.inf)
    np.fill_diagonal(cost, 0)
    missing = []
    for a, b in pairs:
        weight = 1.0
        if errors is not None:
            e = errors.get((a, b), errors.get((b, a)))
            if e is None:
                missing.append((a, b))
            elif not 0 <= e < 1:
                raise ValidationError("link error must be in [0, 1)")
            else:
                weight = 1.0 - 30 * math.log1p(-e)  # one hop plus an error penalty
        cost[a, b] = cost[b, a] = weight
    for k in range(width):
        cost = np.minimum(cost, cost[:, k:k + 1] + cost[k:k + 1, :])
    return pairs, cost, sorted(missing)


@dataclass
class RoutingResult:
    circuit: CircuitIR
    initial_layout: list[int]  # initial_layout[logical] = physical
    final_layout: list[int]
    swaps: int
    report: dict = field(default_factory=dict)


def _dependencies(ops):
    last: dict = {}
    after = [[] for _ in ops]
    waiting = [0] * len(ops)
    for k, ins in enumerate(ops):
        wires = [("q", q) for q in ins.qubits] + [("c", b) for b in ins.clbits]
        if ins.condition is not None:
            wires.append(("c", ins.condition[0]))
        for w in {last[w] for w in wires if w in last}:
            after[w].append(k)
            waiting[k] += 1
        for w in wires:
            last[w] = k
    return after, waiting


def _is_pair(ins):
    return ins.name != "barrier" and len(ins.qubits) == 2 and ins.name != "measure"


def _sabre_pass(ops, layout, pairs, cost, rng, emit):
    after, waiting = _dependencies(ops)
    place = list(layout)
    width = len(cost)
    neighbours = [[] for _ in range(width)]
    for a, b in pairs:
        neighbours[a].append(b); neighbours[b].append(a)
    front = [k for k, w in enumerate(waiting) if not w]
    decay = np.ones(width)
    swaps = stuck = 0
    while front:
        ready = [k for k in front if not _is_pair(ops[k]) or tuple(sorted(place[q] for q in ops[k].qubits)) in pairs]
        if ready:
            for k in sorted(ready):
                front.remove(k)
                if emit is not None:
                    i = ops[k]
                    emit.append(i.name, [place[q] for q in i.qubits], i.params, clbits=i.clbits, condition=i.condition,
                                matrix=i.matrix, label=i.label)
                for j in after[k]:
                    waiting[j] -= 1
                    if not waiting[j]:
                        front.append(j)
            decay[:] = 1
            stuck = 0
            continue
        ahead, queue, seen = [], list(front), set(front)
        while queue and len(ahead) < 20:
            k = queue.pop(0)
            for j in after[k]:
                if j not in seen:
                    seen.add(j); queue.append(j)
                    if _is_pair(ops[j]):
                        ahead.append(j)
        owner = {p: q for q, p in enumerate(place)}
        if stuck > 3 * width:  # guarantee progress when the heuristic circles
            a, b = (place[q] for q in ops[min(front)].qubits)
            step = min(neighbours[a], key=lambda x: cost[a, x] + cost[x, b])
            choices = [(a, step)]
        else:
            choices = sorted({tuple(sorted((place[q], x))) for k in front for q in ops[k].qubits for x in neighbours[place[q]]})

        def score(edge):
            trial = {edge[0]: edge[1], edge[1]: edge[0]}
            at = [trial.get(p, p) for p in place]
            near = sum(cost[at[ops[k].qubits[0]], at[ops[k].qubits[1]]] for k in front) / len(front)
            far = sum(cost[at[ops[k].qubits[0]], at[ops[k].qubits[1]]] for k in ahead) / len(ahead) if ahead else 0
            return max(decay[edge[0]], decay[edge[1]]) * (near + 0.5 * far + 0.01 * cost[edge])
        values = [score(e) for e in choices]
        low = min(values)
        a, b = choices[int(rng.choice([k for k, v in enumerate(values) if v <= low + 1e-12]))]
        for p, r in ((a, b), (b, a)):
            if p in owner:
                place[owner[p]] = r
        if emit is not None:
            emit.swap(a, b)
        decay[a] += 0.001; decay[b] += 0.001
        swaps += 1; stuck += 1
    return place, swaps


def interaction_layout(c: CircuitIR, cost, rng) -> list[int]:
    """Greedy placement: the most connected logical qubits go near each other on low-cost links."""
    n, width = c.n_qubits, len(cost)
    weight = np.zeros((n, n))
    for i in c:
        if _is_pair(i):
            a, b = i.qubits
            weight[a, b] += 1; weight[b, a] += 1
    order, left = [], set(range(n))
    while left:
        q = max(left, key=lambda q: (weight[q, order].sum() if order else 0, weight[q].sum(), -q))
        order.append(q); left.remove(q)
    place, free = [-1] * n, set(range(width))
    for q in order:
        placed = [r for r in range(n) if place[r] >= 0 and weight[q, r]]
        near = {p: sum(weight[q, r] * cost[p, place[r]] for r in placed) + 1e-3 * cost[p].sum() for p in free}
        low = min(near.values())
        p = int(rng.choice([p for p, v in near.items() if v <= low + 1e-12]))
        place[q] = p
        free.remove(p)
    return place


def layout_cost(c: CircuitIR, layout, edges, *, errors=None) -> float:
    """Sum of device distances over all two-qubit gates for a fixed layout (no movement)."""
    _, cost, _ = _device(max(max(layout), max(map(max, edges))) + 1, edges, errors)
    return float(sum(cost[layout[i.qubits[0]], layout[i.qubits[1]]] for i in c if _is_pair(i)))


def sabre_route(c: CircuitIR, edges, *, width: int | None = None, errors=None, trials: int = 8, passes: int = 3,
                seed: int = 0, layout=None) -> RoutingResult:
    """Route one- and two-qubit gates, measurements, resets and conditions onto an undirected coupling graph.

    ``errors`` maps links to two-qubit error rates; lower-error routes are then preferred. The best of
    ``trials`` layouts is kept. A supplied ``layout`` is used unchanged with a single forward pass.
    """
    start = time.perf_counter()
    edges = [tuple(e) for e in edges]
    if not edges:
        raise ValidationError("the device has no links")
    width = width or max(max(map(max, edges)) + 1, c.n_qubits)
    if c.n_qubits > width or width > 400 or len(c) > 50000 or not 1 <= trials <= 64 or not 1 <= passes <= 9:
        raise ResourceLimitExceeded("routing limits exceeded")
    if any(i.is_gate and len(i.qubits) > 2 or i.name == "unitary" and len(i.qubits) > 2 for i in c):
        raise FeatureNotAvailableError("lower gates on three or more qubits first, for example with lower_to_cnot")
    pairs, cost, missing = _device(width, edges, errors)
    ops = list(c)
    if any(math.isinf(cost[a, b]) for a in range(width) for b in range(width)):
        raise ValidationError("the device graph is not connected")

    def quality(out):
        links = [tuple(sorted(i.qubits)) for i in out if _is_pair(i) for _ in range(3 if i.name == "SWAP" else 1)]
        fail = 0.0
        if errors is not None:
            fail = -sum(math.log1p(-errors.get(e, errors.get(e[::-1], 0.0))) for e in links)
        return fail, len(links), out.depth()
    best = None
    for t in range(1 if layout is not None else trials):
        rng = np.random.default_rng([seed, t])
        if layout is not None:
            place = [int(p) for p in layout]
            if len(place) != c.n_qubits or len(set(place)) != len(place) or not all(0 <= p < width for p in place):
                raise ValidationError("layout must give each logical qubit its own physical qubit")
        else:
            place = list(range(c.n_qubits)) if t == 0 else interaction_layout(c, cost, rng) if t % 2 else \
                [int(p) for p in rng.permutation(width)[:c.n_qubits]]
            for k in range(passes - 1 if passes % 2 else passes):
                place, _ = _sabre_pass(ops if k % 2 == 0 else ops[::-1], place, pairs, cost, rng, None)
        out = CircuitIR(width, c.n_clbits, name=c.name, global_phase=c.global_phase)
        final, swaps = _sabre_pass(ops, place, pairs, cost, rng, out)
        key = quality(out)
        if best is None or key < best[0]:
            best = (key, RoutingResult(out, place, final, swaps))
    result = best[1]
    result.report = {"swaps": result.swaps, "two_qubit_cost": best[0][1], "depth": best[0][2], "source_depth": c.depth(),
                     "estimated_success": math.exp(-best[0][0]) if errors is not None else None,
                     "calibration": "none supplied" if errors is None else "supplied by the caller",
                     "links_without_calibration": missing, "trials": 1 if layout is not None else trials, "seed": seed,
                     "seconds": time.perf_counter() - start}
    return result


def baseline_route(c: CircuitIR, edges, *, width: int | None = None) -> RoutingResult:
    """Identity layout, each distant gate brought together along one shortest path; the comparison baseline."""
    edges = [tuple(e) for e in edges]
    width = width or max(max(map(max, edges)) + 1, c.n_qubits)
    pairs, cost, _ = _device(width, edges, None)
    near = [[b for b in range(width) if tuple(sorted((a, b))) in pairs] for a in range(width)]
    place, out, swaps = list(range(c.n_qubits)), CircuitIR(width, c.n_clbits, global_phase=c.global_phase), 0
    for i in c:
        if _is_pair(i):
            while tuple(sorted(place[q] for q in i.qubits)) not in pairs:
                a, b = (place[q] for q in i.qubits)
                step = min(near[a], key=lambda x: cost[x, b])
                out.swap(a, step); swaps += 1
                place = [step if p == a else a if p == step else p for p in place]
        out.append(i.name, [place[q] for q in i.qubits], i.params, clbits=i.clbits, condition=i.condition, matrix=i.matrix)
    return RoutingResult(out, list(range(c.n_qubits)), place, swaps, {"swaps": swaps, "depth": out.depth()})


def compare_routing(circuits, edges, *, seeds=(0,), **options) -> dict:
    """SWAP count and depth of ``sabre_route`` and ``baseline_route`` on the same circuits, target and seeds.

    ``regressions`` lists every run where the search used more SWAPs or a deeper circuit than the baseline.
    """
    rows = []
    for k, c in enumerate(circuits):
        base = baseline_route(c, edges, width=options.get("width"))
        for seed in seeds:
            ours = sabre_route(c, edges, seed=seed, **options)
            rows.append({"circuit": k, "seed": seed, "swaps": ours.swaps, "baseline_swaps": base.swaps, "depth": ours.circuit.depth(),
                         "baseline_depth": base.circuit.depth(), "seconds": ours.report["seconds"]})
    worse = [r for r in rows if r["swaps"] > r["baseline_swaps"] or r["depth"] > r["baseline_depth"]]
    return {"rows": rows, "regressions": worse, "total_swaps": sum(r["swaps"] for r in rows),
            "baseline_total_swaps": sum(r["baseline_swaps"] for r in rows)}


def undo_routing(c: CircuitIR, result: RoutingResult) -> CircuitIR:
    """The routed circuit relabelled so that logical qubits start and end on their own wires (for checking)."""
    width = result.circuit.n_qubits
    spare = [p for p in range(width) if p not in result.initial_layout]
    start = list(result.initial_layout) + spare
    back = {p: q for q, p in enumerate(start)}
    out = CircuitIR(width, c.n_clbits, global_phase=result.circuit.global_phase)
    for i in result.circuit:
        out.append(i.name, [back[q] for q in i.qubits], i.params, clbits=i.clbits, condition=i.condition, matrix=i.matrix)
    at = [back[p] for p in result.final_layout]
    for q in range(c.n_qubits):
        if at[q] != q:
            out.swap(at[q], q)
            at = [q if p == at[q] and k == q else at[q] if p == q else p for k, p in enumerate(at)]
    return out


# ------------------------------------------------------------------ swap networks
def swap_network(permutation, edges, *, swap_seconds: float | None = None) -> dict:
    """Layers of disjoint SWAPs that move the state at wire i to wire permutation[i].

    A path graph 0-1-2-... uses odd-even transposition (at most n layers). Other graphs fix one spanning-tree
    leaf at a time and then pack the SWAPs into the earliest free layer.
    """
    target = [int(p) for p in permutation]
    n = len(target)
    pairs = {tuple(sorted(map(int, e))) for e in edges}
    if sorted(target) != list(range(n)) or n > 400:
        raise ValidationError("a permutation of at most 400 wires is required")
    layers: list[list[tuple[int, int]]] = []
    at = list(target)  # at[w] = destination of the state now at w
    if pairs == {(k, k + 1) for k in range(n - 1)}:
        for r in range(n):
            layer = [(k, k + 1) for k in range(r % 2, n - 1, 2) if at[k] > at[k + 1]]
            for a, b in layer:
                at[a], at[b] = at[b], at[a]
            if layer:
                layers.append(layer)
    else:
        near = [[] for _ in range(n)]
        for a, b in pairs:
            near[a].append(b); near[b].append(a)
        alive, moves = set(range(n)), []

        def path(a, b):
            back, queue = {a: a}, [a]
            for x in queue:
                for y in near[x]:
                    if y in alive and y not in back:
                        back[y] = x; queue.append(y)
            if b not in back:
                raise ValidationError("the device graph is not connected")
            out = [b]
            while out[-1] != a:
                out.append(back[out[-1]])
            return out[::-1]
        while len(alive) > 1:
            root = min(alive)
            order = [root]  # the last vertex reached by a breadth-first search can be removed safely
            for x in order:
                order += [y for y in near[x] if y in alive and y not in order]
            if len(order) < len(alive):
                raise ValidationError("the device graph is not connected")
            leaf = order[-1]
            walk = path(at.index(leaf), leaf)
            for a, b in zip(walk, walk[1:]):
                at[a], at[b] = at[b], at[a]
                moves.append((a, b))
            alive.remove(leaf)
        level = [0] * n
        for a, b in moves:
            k = max(level[a], level[b])
            if k == len(layers):
                layers.append([])
            layers[k].append((min(a, b), max(a, b)))
            level[a] = level[b] = k + 1
    if at != list(range(n)):
        raise ValidationError("swap network did not reach the permutation")
    return {"layers": layers, "swaps": sum(map(len, layers)), "depth": len(layers),
            "seconds_estimate": None if swap_seconds is None else len(layers) * swap_seconds}


# ------------------------------------------------------------------ schedules and decoupling
@dataclass(frozen=True)
class Segment:
    """One timeline entry; ``kind`` is 'op', 'idle' or 'dd' (a decoupling pulse)."""
    kind: str
    start: float
    duration: float
    qubits: tuple[int, ...]
    instruction: object = None


def timeline(c: CircuitIR, durations, *, decouple: str | None = None, min_idle: float = 0.0) -> dict:
    """As-late-as-possible schedule with explicit idle segments.

    ``durations`` maps gate names to seconds. ``decouple`` fills idle gaps with 'XX' or 'XY4' pulses (zero
    width, evenly spaced, total identity up to phase). Idle time before a qubit's first operation is not listed,
    because the qubit is still in its ground state.
    """
    sequences = {None: "", "XX": "XX", "XY4": "XYXY"}
    if decouple not in sequences:
        raise ValidationError("decouple must be None, 'XX' or 'XY4'")
    ops = list(c)
    absent = {i.name for i in ops if i.name != "barrier"} - set(durations)
    if absent:
        raise ValidationError(f"no duration for {sorted(absent)}")
    if any(not math.isfinite(durations[i.name]) or durations[i.name] < 0 for i in ops if i.name != "barrier"):
        raise ValidationError("durations must be finite and non-negative")
    wires = [[("q", q) for q in i.qubits] + [("c", b) for b in i.clbits] + ([("c", i.condition[0])] if i.condition else []) for i in ops]
    end: dict = {}
    begin = [0.0] * len(ops)
    for k in range(len(ops) - 1, -1, -1):  # schedule backwards from the end
        d = 0.0 if ops[k].name == "barrier" else durations[ops[k].name]
        t = max((end.get(w, 0.0) for w in wires[k]), default=0.0) + d
        begin[k] = t
        for w in wires[k]:
            end[w] = t
    total = max(begin, default=0.0)
    segments, busy = [], {}
    for k in sorted(range(len(ops)), key=lambda k: (total - begin[k], k)):
        i = ops[k]
        t, d = total - begin[k], 0.0 if i.name == "barrier" else durations[i.name]
        for q in i.qubits:
            if q in busy and t - busy[q] > max(min_idle, 1e-15):
                segments += _idle(q, busy[q], t - busy[q], sequences[decouple])
            busy[q] = t + d
        segments.append(Segment("op", t, d, i.qubits, i))
    for q, t in busy.items():
        if total - t > max(min_idle, 1e-15):
            segments += _idle(q, t, total - t, sequences[decouple])
    segments.sort(key=lambda s: s.start)
    return {"segments": segments, "duration": total, "idle_seconds": sum(s.duration for s in segments if s.kind == "idle"),
            "pulses": sum(s.kind == "dd" for s in segments), "decouple": decouple}


def _idle(q, start, length, pulses):
    if not pulses:
        return [Segment("idle", start, length, (q,))]
    out, t, gap = [], start, length / len(pulses)
    for k, p in enumerate(pulses):
        lead = gap / 2 if k == 0 else gap
        out += [Segment("idle", t, lead, (q,)), Segment("dd", t + lead, 0.0, (q,), p)]
        t += lead
    return out + [Segment("idle", t, gap / 2, (q,))]


def idle_noise_fidelity(c: CircuitIR, schedule: dict, *, detuning: float, samples: int = 200, seed: int = 0) -> dict:
    """Mean state fidelity when each qubit has a random, constant frequency offset during idle time.

    Offsets are normal with standard deviation ``detuning`` (radians per second), fixed within one sample. Gates
    and pulses are ideal. This slow noise is what decoupling removes; it does not model fast noise or pulse error.
    """
    if c.n_qubits > 10 or not 1 <= samples <= 5000 or detuning < 0:
        raise ResourceLimitExceeded("idle-noise model limits exceeded")
    if any(i.condition or i.name in {"measure", "reset"} for i in c):
        raise FeatureNotAvailableError("the idle-noise model covers static circuits")
    ideal = c.statevector()
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(samples):
        delta = rng.normal(0, detuning, c.n_qubits) if detuning else np.zeros(c.n_qubits)
        noisy = CircuitIR(c.n_qubits)
        for s in schedule["segments"]:
            if s.kind == "idle":
                noisy.rz(delta[s.qubits[0]] * s.duration, s.qubits[0])
            elif s.kind == "dd":
                noisy.append(s.instruction, s.qubits)
            else:
                noisy.append(s.instruction.name, s.instruction.qubits, s.instruction.params, matrix=s.instruction.matrix)
        values.append(abs(np.vdot(ideal, noisy.statevector())) ** 2)
    return {"fidelity": float(np.mean(values)), "standard_error": float(np.std(values) / math.sqrt(samples)), "samples": samples, "seed": seed}


_PAULI_NAMES = "IXYZ"


def pauli_twirl(c: CircuitIR, *, seed: int = 0) -> CircuitIR:
    """Surround every CNOT and CZ with random Paulis that cancel, so the ideal circuit is unchanged up to phase."""
    rng = np.random.default_rng(seed)
    bits = {"I": (0, 0), "X": (1, 0), "Y": (1, 1), "Z": (0, 1)}
    name = {v: k for k, v in bits.items()}
    out = CircuitIR(c.n_qubits, c.n_clbits, name=c.name, global_phase=c.global_phase)
    for i in c:
        if i.name not in {"CNOT", "CZ"} or i.condition:
            out.append(i.name, i.qubits, i.params, clbits=i.clbits, condition=i.condition, matrix=i.matrix)
            continue
        a, b = i.qubits
        before = [_PAULI_NAMES[k] for k in rng.integers(4, size=2)]
        (xa, za), (xb, zb) = bits[before[0]], bits[before[1]]
        after = (name[xa, za ^ zb], name[xb ^ xa, zb]) if i.name == "CNOT" else (name[xa, za ^ xb], name[xb, zb ^ xa])
        for q, p in zip((a, b), before):
            if p != "I":
                out.append(p, [q])
        out.append(i.name, i.qubits)
        for q, p in zip((a, b), after):
            if p != "I":
                out.append(p, [q])
    return out


__all__ = ["RoutingResult", "sabre_route", "baseline_route", "compare_routing", "undo_routing", "interaction_layout", "layout_cost", "swap_network",
           "Segment", "timeline", "idle_noise_fidelity", "pauli_twirl"]
