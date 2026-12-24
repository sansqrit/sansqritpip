"""Surface codes at work: memory with real check circuits, joining and splitting patches, moving them, putting states in, and codes that change every step.

    e = surface_memory(3, rounds=3, noise=Noise.same(0.003))
    failure_rate(e.model(), shots=2000)

    surgery_cnot(3, Noise(idle=0.001, read=0.001))      # a CNOT gate between two patches by joint measurements
    honeycomb_memory(2, rounds=12, noise=Noise(0.001))  # a code without fixed logical operators

Every function returns an :class:`~sansqrit.faults_a36.Experiment`; its relations are found and checked there. Except for :func:`surface_memory`,
checks are measured as a whole ("idle" errors on data before each round, "read" errors on results), not with helper qubits and gates.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from itertools import product as every
from typing import Any

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError
from .faults_a36 import Experiment, Noise, failure_rate

Place = tuple[int, int]


def patch(x: int, y: int, width: int, height: int) -> dict[str, list[dict[Place, str]]]:
    """Checks and logical words of a rotated surface code on data places x..x+width-1, y..y+height-1.

    Z checks end at the left and right edge, X checks at the top and bottom. The logical Z is a row, the logical X a column. ``height`` must be odd."""
    if width < 2 or height < 3 or not height & 1 or width * height > 1500:
        raise ValidationError("a patch is at least 2 wide and 3 high, with an odd height")
    checks, corners = [], []
    for i, j in every(range(x, x + width + 1), range(y, y + height + 1)):
        kind = "XZ"[(i + j) & 1]
        cells = [(a, b) for a in (i - 1, i) for b in (j - 1, j) if x <= a < x + width and y <= b < y + height]
        side, end = i in (x, x + width), j in (y, y + height)
        if len(cells) == 4 or (len(cells) == 2 and ((side and kind == "Z") or (end and kind == "X"))):
            checks.append({c: kind for c in cells})
            corners.append((i - 1, j - 1))
    return {"checks": checks, "corners": corners, "Z": [{(x + k, y): "Z" for k in range(width)}], "X": [{(x, y + k): "X" for k in range(height)}]}


class _Board:
    """Places with qubit numbers."""

    def __init__(self, places: Iterable[Place]):
        self.at = {p: k for k, p in enumerate(sorted(set(places)))}

    def words(self, rows: Iterable[Mapping[Place, str]]) -> list[dict[int, str]]:
        return [{self.at[p]: c for p, c in r.items()} for r in rows]


def _join(*rows: Mapping[Place, str]) -> dict[Place, str]:
    out: dict[Place, str] = {}
    for r in rows:
        for p, c in r.items():
            if p in out and out[p] != c:
                raise ValidationError("words of one kind are needed")
            if p in out:
                del out[p]
            else:
                out[p] = c
    return out


def _rounds(e: Experiment, words: Sequence[Mapping[int, str]], rounds: int, noise: Noise) -> None:
    busy = sorted({q for w in words for q in w})
    for _ in range(rounds):
        e.noise1(busy, noise.idle)
        e.measure(words, flip=noise.read)


def _prepare(e: Experiment, qubits: Iterable[int], basis: str, noise: Noise) -> None:
    qubits = list(qubits)
    e.reset(qubits, basis)
    for q in qubits:
        e.error({q: "Z" if basis == "X" else "X"}, noise.start)


# ------------------------------------------------------------------ memory with check circuits
_ORDER = {"X": ((0, 0), (1, 0), (0, 1), (1, 1)), "Z": ((0, 0), (0, 1), (1, 0), (1, 1))}  # hooks run across the logical word that they could shorten


def surface_memory(distance: int, *, rounds: int | None = None, noise: Noise = Noise(), basis: str = "Z", order: Mapping[str, Sequence[Place]] | None = None) -> Experiment:
    """Keeps a logical value for some rounds. Every check has a helper qubit and four CNOT gates; ``order`` changes the order of the four corners.

    Noise: ``pair`` after each CNOT, ``idle`` on data once per round and after each H gate, ``read`` on helper results, ``start`` after each reset."""
    rounds = distance if rounds is None else rounds
    if basis not in ("X", "Z") or distance < 3 or not distance & 1 or distance > 15 or not 1 <= rounds <= 100:
        raise ValidationError("an odd distance from 3 to 15, 1 to 100 rounds and the basis X or Z are needed")
    p, order = patch(0, 0, distance, distance), order or _ORDER
    board = _Board(q for c in p["checks"] for q in c)
    data, checks = len(board.at), p["checks"]
    e = Experiment(data + len(checks))
    helper = range(data, data + len(checks))
    kinds = [next(iter(c.values())) for c in checks]
    turned = [h for h, k in zip(helper, kinds) if k == "X"]
    words = board.words(checks)
    e.reset(range(data), basis)
    e.known(board.words(p[basis]), checks=words)
    for _ in range(rounds):
        e.noise1(range(data), noise.idle)
        _prepare(e, helper, "Z", noise)
        e.gate("H", *turned)
        e.noise1(turned, noise.idle)
        for step in range(4):
            pairs = []
            for h, c, k, (a, b) in zip(helper, checks, kinds, p["corners"]):
                i, j = order[k][step]
                if (a + i, b + j) in c:
                    d = board.at[a + i, b + j]
                    pairs.append((h, d) if k == "X" else (d, h))
            e.gate("CX", *pairs)
            e.noise2(pairs, noise.pair)
        e.gate("H", *turned)
        e.noise1(turned, noise.idle)
        e.measure([{h: "Z"} for h in helper], flip=noise.read)
    e.known(board.words(p[basis]), checks=words)
    return e


# ------------------------------------------------------------------ one code after another
def change_code(stages: Sequence[Mapping[str, Any]], noise: Noise, *, known: Sequence[Mapping[Place, str]], final: Sequence[Mapping[Place, str]]) -> Experiment:
    """Measure the checks of one code after another. A stage is ``{"checks": [...], "rounds": r, "new": {place: basis}, "drop": {place: basis}}``: ``new``
    places are prepared before it, ``drop`` places are measured one by one after it. ``known`` words are prepared in the first code; ``final`` words are read
    in the last one. If the value of a final word does not follow from the known ones, this is an error."""
    places = {q for s in stages for c in s["checks"] for q in c} | {q for s in stages for part in ("new", "drop") for q in s.get(part, {})}
    board = _Board(places)
    e = Experiment(len(board.at))
    e.known(board.words(known), checks=board.words(stages[0]["checks"]))
    for s in stages:
        for basis in "XZ":
            _prepare(e, [board.at[q] for q, b in s.get("new", {}).items() if b == basis], basis, noise)
        _rounds(e, board.words(s["checks"]), s["rounds"], noise)
        if s.get("drop"):
            e.noise1([board.at[q] for q in s["drop"]], noise.idle)
            e.measure(board.words([{q: b} for q, b in s["drop"].items()]), flip=noise.read)
    e.known(board.words(final), checks=board.words(stages[-1]["checks"]))
    return e


def _cells(x: int, y: int, w: int, h: int) -> set[Place]:
    return set(every(range(x, x + w), range(y, y + h)))


def resize(start: tuple[int, int, int, int], end: tuple[int, int, int, int], noise: Noise = Noise(), *, rounds: int = 3, basis: str = "Z") -> Experiment:
    """Grow, shrink or move a patch: first both rectangles together become one patch, then the rest is measured away. Rectangles are (x, y, width, height).

    They must have the same rows or the same columns."""
    (x1, y1, w1, h1), (x2, y2, w2, h2) = start, end
    if basis not in ("X", "Z") or not ((y1, h1) == (y2, h2) or (x1, w1) == (x2, w2)):
        raise ValidationError("the rectangles need the same rows or the same columns")
    left, low, right, high = min(x1, x2), min(y1, y2), max(x1 + w1, x2 + w2), max(y1 + h1, y2 + h2)
    fill = "Z" if (y1, h1) == (y2, h2) else "X"  # the kind of check that ends at the edge that moves
    a, whole, b = patch(*start), patch(left, low, right - left, high - low), patch(*end)
    big = _cells(left, low, right - left, high - low)
    stages = [{"checks": a["checks"], "rounds": rounds}, {"checks": whole["checks"], "rounds": rounds, "new": {q: fill for q in big - _cells(*start)}, "drop": {q: fill for q in big - _cells(*end)}}, {"checks": b["checks"], "rounds": rounds}]
    return change_code(stages, noise, known=a[basis], final=b[basis])


def joint_measurement(distance: int, kind: str = "ZZ", noise: Noise = Noise(), *, rounds: int | None = None, known: str = "result") -> Experiment:
    """Measure Z Z or X X of two patches by joining them for some rounds and splitting them again.

    ``known="result"``: both patches have known values and the joint result must fit. ``"other"``: the other joint value (X X or Z Z), which must survive."""
    if kind not in ("ZZ", "XX") or known not in ("result", "other") or distance < 3 or not distance & 1:
        raise ValidationError("ZZ or XX, 'result' or 'other', and an odd distance from 3")
    d, rounds = distance, distance if rounds is None else rounds
    step = (0, d + 1) if kind == "ZZ" else (d + 1, 0)
    a, b = patch(0, 0, d, d), patch(*step, d, d)
    whole = patch(0, 0, d, 2 * d + 1) if kind == "ZZ" else patch(0, 0, 2 * d + 1, d)
    fill = "X" if kind == "ZZ" else "Z"
    seam = {q: fill for q in ({(k, d) for k in range(d)} if kind == "ZZ" else {(d, k) for k in range(d)})}
    two = a["checks"] + b["checks"]
    stages = [{"checks": two, "rounds": 1}, {"checks": whole["checks"], "rounds": rounds, "new": seam, "drop": seam}, {"checks": two, "rounds": 1}]
    own = kind[0]
    if known == "result":
        words = a[own] + b[own]
    else:
        words = [_join(a[fill][0], b[fill][0])]
    return change_code(stages, noise, known=words, final=words)


CNOT_CASES = {"ZZ": ("Z", "Z"), "XX": ("X", "X"), "XZ": ("X", "Z")}


def surgery_cnot(distance: int, noise: Noise = Noise(), *, rounds: int | None = None, case: str = "ZZ") -> Experiment:
    """A CNOT gate between two patches with a third one between them: Z Z with the control, X X with the target, then the third one is read.

    ``case`` names what is known before: Z or X of control and target. The words that must follow (X becomes X X, Z becomes Z Z) are compared at the end
    with the results of the joint measurements included, as a control program would do."""
    if case not in CNOT_CASES or distance < 3 or not distance & 1:
        raise ValidationError("the cases are ZZ, XX and XZ; the distance is odd and at least 3")
    d, rounds = distance, distance if rounds is None else rounds
    control, helper, target = (0, 0, d, d), (0, d + 1, d, d), (d + 1, d + 1, d, d)
    c, h, t = patch(*control), patch(*helper), patch(*target)
    tall, wide = patch(0, 0, d, 2 * d + 1), patch(0, d + 1, 2 * d + 1, d)
    seam1, seam2 = {(k, d): "X" for k in range(d)}, {(d, d + 1 + k): "Z" for k in range(d)}
    alone = c["checks"] + h["checks"] + t["checks"]
    stages = [{"checks": c["checks"] + t["checks"], "rounds": 1},
              {"checks": alone, "rounds": rounds, "new": {q: "X" for q in _cells(*helper)}},
              {"checks": tall["checks"] + t["checks"], "rounds": rounds, "new": seam1, "drop": seam1},
              {"checks": alone, "rounds": 1},
              {"checks": c["checks"] + wide["checks"], "rounds": rounds, "new": seam2, "drop": seam2},
              {"checks": alone, "rounds": rounds, "drop": {q: "Z" for q in _cells(*helper)}},
              {"checks": c["checks"] + t["checks"], "rounds": 1}]
    before = [w for w in (c[CNOT_CASES[case][0]][0], t[CNOT_CASES[case][1]][0])]
    after = {"Zc": c["Z"][0], "Zt": _join(c["Z"][0], t["Z"][0]), "Xc": _join(c["X"][0], t["X"][0]), "Xt": t["X"][0]}
    return change_code(stages, noise, known=before, final=[after[CNOT_CASES[case][0] + "c"], after[CNOT_CASES[case][1] + "t"]])


# ------------------------------------------------------------------ a code that changes every step
def honeycomb(size: int) -> dict[str, Any]:
    """Six-sided tiles in three colours on a torus with 18 size^2 qubits. The edges of colour c join tiles of colour c and are measured as X X, Y Y or Z Z."""
    if not 1 <= size <= 6:
        raise ResourceLimitExceeded("sizes from 1 to 6")
    n = 3 * size
    a, b = (lambda i, j: 2 * ((i % n) * n + j % n)), (lambda i, j: 2 * ((i % n) * n + j % n) + 1)
    tiles, edges = [], ([], [], [])
    for i, j in every(range(n), range(n)):
        colour = (i - j) % 3
        ring = [a(i, j), b(i, j), a(i + 1, j), b(i + 1, j - 1), a(i + 1, j - 1), b(i, j - 1)]
        tiles.append({"colour": colour, "word": {q: "XYZ"[colour] for q in ring}})
        # three tiles meet at a(i, j): (i, j), (i-1, j) and (i-1, j+1); an edge there has the colour of the tile that it does not border
        for q, c in ((b(i, j), colour + 2), (b(i - 1, j), colour), (b(i, j - 1), colour + 1)):
            edges[c % 3].append((a(i, j), q))
    return {"qubits": 2 * n * n, "tiles": tiles, "edges": [[{p: "XYZ"[c], q: "XYZ"[c]} for p, q in rows] for c, rows in enumerate(edges)]}


def honeycomb_memory(size: int = 1, *, rounds: int = 12, noise: Noise = Noise()) -> Experiment:
    """Pairs of colour 0, 1, 2, 0, ... are measured. The two logical qubits live in words that change with every round and are followed here.

    After four rounds without noise the logical values are recorded, then ``rounds`` rounds with noise and five without."""
    if rounds < 3 or rounds > 300:
        raise ValidationError("3 to 300 rounds")
    g = honeycomb(size)
    e, tiles = Experiment(g["qubits"]), [t["word"] for t in g["tiles"]]
    for k in range(4):
        e.measure(g["edges"][k % 3], stabilizers=tiles)
    words = _free_words(e)
    e.known(words)
    for k in range(4, 4 + rounds):
        e.noise1(range(g["qubits"]), noise.idle)
        e.measure(g["edges"][k % 3], flip=noise.read, stabilizers=tiles)
    for k in range(4 + rounds, 9 + rounds):  # a wrong result shows its last effect four rounds later
        e.measure(g["edges"][k % 3], stabilizers=tiles)
    e.known(e.followed())
    return e


def _free_words(e: Experiment) -> list[tuple[int, int, int]]:
    """Commuting words that commute with all stabilizers of the state and are not among them: half of the logical operators."""
    n = e.n
    rows, span = [], {}

    def reduce(v):
        while v and v.bit_length() in span:
            v ^= span[v.bit_length()]
        return v

    def add(v):
        v = reduce(v)
        if v:
            span[v.bit_length()] = v
        return bool(v)
    for r in e.tracker.rows:
        add(r[0] | r[1] << n)
    space = [1 << k for k in range(2 * n)]  # words that commute with everything so far
    swap = lambda v: v >> n | (v & (1 << n) - 1) << n
    for r in e.tracker.rows:
        w = swap(r[0] | r[1] << n)
        odd = [v for v in space if (v & w).bit_count() & 1]
        if odd:
            space = [v for v in space if not (v & w).bit_count() & 1] + [v ^ odd[0] for v in odd[1:]]
    for v in sorted(space, key=int.bit_count):
        if all(not (v & swap(u)).bit_count() & 1 for u in rows) and add(v):
            rows.append(v)
    mask = (1 << n) - 1
    return [(v & mask, v >> n, (v & v >> n & mask).bit_count() % 4) for v in rows]


# ------------------------------------------------------------------ putting a state into a patch
def inject(distance: int, noise: Noise = Noise(), *, state: str = "Y", rounds: int = 2, corner: bool = True) -> Experiment:
    """One qubit in the eigenstate of X, Y or Z becomes the logical state of a patch. The other places start in 0 or +, so that row and column of the
    special qubit grow into the logical words. The first ``rounds`` rounds are meant for postselection: use ``keep=lambda s: not s.any()``."""
    if state not in ("X", "Y", "Z") or distance < 3 or not distance & 1 or rounds < 1:
        raise ValidationError("X, Y or Z, an odd distance from 3 and at least one round")
    d, p = distance, patch(0, 0, distance, distance)
    board = _Board(_cells(0, 0, d, d))
    spot = (0, 0) if corner else (d // 2, d // 2)
    e = Experiment(d * d)
    for q in _cells(0, 0, d, d) - {spot}:
        i, j = q[0] - spot[0], q[1] - spot[1]
        _prepare(e, [board.at[q]], "Z" if abs(i) > abs(j) or (abs(i) == abs(j) and i * j > 0) else "X", noise)
    e.known([{board.at[spot]: state}])
    e.noise1([board.at[spot]], noise.start)
    _rounds(e, board.words(p["checks"]), rounds, noise)
    row, column = {(k, spot[1]): "Z" for k in range(d)}, {(spot[0], k): "X" for k in range(d)}
    word = {"Z": row, "X": column, "Y": {**row, **column, spot: "Y"}}[state]
    e.known(board.words([word]), checks=board.words(p["checks"]))
    return e


def injected_error(distance: int, p: float, *, shots: int = 20_000, seed: int = 0, rounds: int = 2, corner: bool = True) -> dict[str, Any]:
    """Logical error of an injected state after throwing away every run with a broken relation, for the three states, and the share of runs that is kept.

    The first-order part comes from counting the single faults that nobody notices; the rate from samples must fit to it for small p."""
    if not 0 < p < 0.2:
        raise ValidationError("a chance between 0 and 0.2")
    out: dict[str, Any] = {"p": p, "distance": distance}
    for state in "XYZ":
        m = inject(distance, Noise(p, p, p, p), state=state, rounds=rounds, corner=corner).model(split=False)
        h, l, chance = m.arrays()
        hidden = (h.sum(0) == 0) & (l.sum(0) > 0)
        r = failure_rate(m, decoder=_Nothing(m), shots=shots, seed=seed, keep=lambda s: not s.any())
        out[state] = {"first_order": float(chance[hidden].sum()), "rate": r["rate"], "interval95": r["interval95"], "kept": r["kept"] / shots}
    return out


class _Nothing:
    """Corrects nothing; for experiments that throw away all runs with a broken relation."""

    name = "postselection"

    def __init__(self, model: Any):
        self.h, self.l, _ = model.arrays()

    def decode(self, syndrome: Any) -> np.ndarray:
        return np.zeros(self.h.shape[1], np.uint8)


def compare_rates(experiments: Mapping[str, Experiment], *, shots: int = 2000, seed: int = 0) -> dict[str, dict[str, Any]]:
    """Failure rates with 95% intervals, decoder time and sizes of several experiments."""
    out = {}
    for name, e in experiments.items():
        r = failure_rate(e.model(), shots=shots, seed=seed)
        out[name] = {k: r[k] for k in ("rate", "interval95", "median_latency_seconds", "p99_latency_seconds", "decoder", "detectors", "shots")} | {"qubits": e.n, "results": e.results}
    return out


def per_round(rate: float, rounds: int) -> float:
    """The failure rate of one round, if each of the rounds turns the logical value with the same chance."""
    if not 0 <= rate <= 0.5 or rounds < 1:
        raise ValidationError("a rate up to one half and at least one round")
    return (1 - (1 - 2 * rate) ** (1 / rounds)) / 2 if rate < 0.5 else math.nan


__all__ = ["patch", "surface_memory", "change_code", "resize", "joint_measurement", "CNOT_CASES", "surgery_cnot", "honeycomb", "honeycomb_memory", "inject", "injected_error", "compare_rates", "per_round"]
