"""Entangled pairs over a network: how good they are, how long they take, and what they cost.

A pair is described by the chances of its four Pauli errors, ``(none, X, Z, Y)``, relative to the state |00> + |11>. This is exact for Pauli
noise. Loss of energy in a memory is replaced by Pauli noise with the same fidelity. Swapping, purification and waiting act on these numbers.

Assumptions of every simulation here: links succeed independently with a fixed chance per attempt, each end keeps one pair per link, and a
failed swap costs both pairs. Times and chances are given by the caller; nothing describes a real network.
"""
from __future__ import annotations

import heapq
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product
from typing import Any

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError


def _pair(p: Any) -> np.ndarray:
    p = np.asarray(p, float)
    if p.shape != (4,) or not np.isfinite(p).all() or p.min() < -1e-12 or abs(p.sum() - 1) > 1e-9:
        raise ValidationError("a pair is four chances (none, X, Z, Y) that add up to 1")
    return p


def werner(fidelity: float) -> np.ndarray:
    """A pair with this fidelity whose three errors are equally likely."""
    if not 0 <= fidelity <= 1:
        raise ValidationError("the fidelity is between 0 and 1")
    return np.array([fidelity, *[(1 - fidelity) / 3] * 3])


_XOR = np.array([[a ^ b for b in range(4)] for a in range(4)])


def connect(a: Any, b: Any) -> np.ndarray:
    """Join two pairs at a middle station by a Bell measurement: their errors add up."""
    a, b = _pair(a), _pair(b)
    return np.array([a @ b[_XOR[e]] for e in range(4)])


def density(p: Any) -> np.ndarray:
    """The pair as a 4 by 4 density matrix."""
    out = np.zeros((4, 4), complex)
    for chance, m in zip(_pair(p), (np.eye(2), np.array([[0, 1], [1, 0]]), np.diag([1, -1]), np.array([[0, -1j], [1j, 0]]))):
        v = np.kron(np.eye(2), m) @ np.array([1, 0, 0, 1]) / math.sqrt(2)
        out += chance * np.outer(v, v.conj())
    return out


@dataclass(frozen=True)
class Memory:
    """A stored qubit loses energy with time ``t1`` and phase with ``t2`` (at most 2 t1). Infinite times are perfect."""

    t1: float = math.inf
    t2: float = math.inf

    def __post_init__(self):
        if not self.t1 > 0 or not 0 < self.t2 <= 2 * self.t1:
            raise ValidationError("t1 must be positive and t2 between 0 and 2 t1")

    def errors(self, time: float) -> np.ndarray:
        """Chances (none, X, Z, Y) after ``time``. Same fidelity of a stored half of a pair as the full noise."""
        if not time >= 0:
            raise ValidationError("time cannot be negative")
        a, b = math.exp(-time / self.t1), math.exp(-time / self.t2)
        flip = (1 - a) / 4
        return np.array([(1 + a + 2 * b) / 4, flip, (1 + a - 2 * b) / 4, flip])


def purify(a: Any, b: Any, *, method: str = "dejmps", gate_error: float = 0.0, read_error: float = 0.0) -> tuple[np.ndarray, float]:
    """Use up pair ``b`` to improve pair ``a``. Returns the pair that is left and the chance that it is kept.

    Both ends apply a CNOT, measure ``b`` and keep ``a`` if their bits agree. ``dejmps`` first exchanges the roles of Y and Z errors.
    ``gate_error``: chance of any of the 15 Pauli errors after each of the two CNOTs; ``read_error``: chance of a wrong bit."""
    a, b = _pair(a), _pair(b)
    if method not in ("dejmps", "bbpssw") or not 0 <= gate_error <= 1 or not 0 <= read_error <= 0.5:
        raise ValidationError("method is 'dejmps' or 'bbpssw'; errors are chances")
    if method == "dejmps":
        a, b = a[[0, 1, 3, 2]], b[[0, 1, 3, 2]]
    joint = np.zeros((4, 4))
    for e, f in product(range(4), repeat=2):  # errors: bit 0 is X, bit 1 is Z
        joint[e ^ (f & 2), f ^ (e & 1)] += a[e] * b[f]
    # a two-qubit error at one end hits both pairs; an error at either end counts the same
    for _ in range(2):
        moved = sum(joint[_XOR[e]][:, _XOR[f]] for e, f in product(range(4), repeat=2) if e or f)
        joint = (1 - gate_error) * joint + gate_error / 15 * moved
    wrong = 2 * read_error * (1 - read_error)
    good, bad = joint[:, [0, 2]].sum(axis=1), joint[:, [1, 3]].sum(axis=1)
    kept = (1 - wrong) * good + wrong * bad
    chance = float(kept.sum())
    if chance <= 0:
        raise ValidationError("these pairs are never kept")
    return kept / chance, chance


# ------------------------------------------------------------------ repeaters
@dataclass(frozen=True)
class Link:
    """Neighbouring stations: each attempt takes ``attempt_time`` and gives a pair with ``chance``."""

    chance: float
    attempt_time: float = 1.0
    pair: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    length: float = 0.0  # only for the delay of messages, in units of time

    def __post_init__(self):
        if not 0 < self.chance <= 1 or not self.attempt_time > 0 or not self.length >= 0:
            raise ValidationError("chance is above 0 and at most 1, times are positive")
        object.__setattr__(self, "pair", tuple(_pair(self.pair).tolist()))


def first_all_ready(links: Sequence[Link], *, limit: int = 10_000_000) -> float:
    """Exact mean time until every link has a pair, for equal attempt times, all trying at once."""
    if not links or len({x.attempt_time for x in links}) != 1 or len(links) > 20:
        raise ValidationError("1 to 20 links with the same attempt time are needed")
    total = 0.0
    for mask in range(1, 1 << len(links)):
        fail = math.prod(1 - x.chance for k, x in enumerate(links) if mask >> k & 1)
        total += (-1) ** (mask.bit_count() + 1) / (1 - fail)
    return total * links[0].attempt_time


def repeater(links: Sequence[Link], *, memory: Memory = Memory(), swap_chance: float = 1.0, swap_error: float = 0.0, cutoff: float = math.inf, pump: int = 0, trials: int = 2000, seed: int = 0, max_events: int = 5_000_000) -> dict[str, Any]:
    """Pairs between the ends of a chain. Halves are finished first and then joined (nested swapping).

    ``cutoff``: a finished half that waits longer is thrown away and made again. ``pump``: every link is improved this many times with a
    fresh pair. ``swap_error``: chance of a random Pauli error of the joined pair, all three equally likely.
    Returns times, fidelity, link pairs and swaps used per delivered pair, with standard errors."""
    n = len(links)
    if not 1 <= n <= 64 or not 0 < swap_chance <= 1 or not 0 <= swap_error <= 1 or not cutoff > 0 or not 0 <= pump <= 5 or not 1 <= trials <= 1_000_000:
        raise ValidationError("1 to 64 links, chances between 0 and 1, a positive cutoff and at most 5 rounds of improvement are needed")
    rng, count = np.random.default_rng(seed), [0, 0]
    noise = werner(1 - swap_error)
    budget = [max_events]

    def spend():
        budget[0] -= 1
        if budget[0] < 0:
            raise ResourceLimitExceeded(f"more than {max_events} events; the chances are too small for a simulation")

    def wait(p, time):
        """Both ends store the pair."""
        if time <= 0 or math.isinf(memory.t2) and math.isinf(memory.t1):
            return p
        e = memory.errors(time)
        return connect(connect(p, e), e)

    def link(k, start):
        x = links[k]

        def fresh(at):
            spend()
            count[0] += 1
            return at + rng.geometric(x.chance) * x.attempt_time, np.array(x.pair)
        while True:
            t, p = fresh(start)
            ok = True
            for _ in range(pump):
                t2, q = fresh(t)
                p, chance = purify(wait(p, t2 - t), q)
                t = t2 + x.length  # the bits have to be compared
                p = wait(p, x.length)
                if rng.random() > chance:
                    ok, start = False, t
                    break
            if ok:
                return t, p

    def make(i, j, start):
        if j - i == 1:
            return link(i, start)
        mid, delay = (i + j) // 2, sum(x.length for x in links[i:j])
        while True:
            (ta, a), (tb, b) = make(i, mid, start), make(mid, j, start)
            while abs(ta - tb) > cutoff:  # the first one is too old when the second arrives: make it again
                if ta < tb:
                    ta, a = make(i, mid, ta + cutoff)
                else:
                    tb, b = make(mid, j, tb + cutoff)
            t = max(ta, tb)
            spend()
            count[1] += 1
            if rng.random() <= swap_chance:
                p = connect(connect(wait(a, t - ta), wait(b, t - tb)), noise)
                return t + delay, wait(p, delay)
            start = t + delay
    times, pairs = np.zeros(trials), np.zeros((trials, 4))
    for k in range(trials):
        times[k], pairs[k] = make(0, n, 0.0)
    f, spread = pairs[:, 0], math.sqrt(max(trials - 1, 1))
    return {"mean_time": float(times.mean()), "time_error": float(times.std() / spread), "time_95_percent": float(np.quantile(times, 0.95)), "rate": float(1 / times.mean()), "pair": pairs.mean(axis=0), "fidelity": float(f.mean()), "fidelity_error": float(f.std() / spread),
            "link_pairs": count[0] / trials, "swaps": count[1] / trials, "memories": 2 * n, "trials": trials, "assumptions": "independent links, one stored pair per link and end, nested swapping, a failed swap costs both halves"}



def repeater_study(kilometres: Sequence[float], parts: Sequence[int], *, efficiency: float = 1.0, loss_per_km: float = 0.2, pulses_per_second: float = 1e9, memory: Memory = Memory(), swap_error: float = 0.0, trials: int = 1000, seed: int = 0) -> list[dict[str, Any]]:
    """Secret bits per second between two ends of a fibre, with repeaters against the best that is possible without one.

    Without a repeater no method gives more than -log2(1 - t) secret bits per pulse, t being the transmission (Pirandola and others 2017); that limit is given
    the fast source ``pulses_per_second`` and perfect detectors. A repeater with ``parts`` links has one memory per link end and must wait for the light and the
    answer in every attempt; a pair gives 1 - h(bit errors) - h(phase errors) secret bits. Loss is in dB. Nothing here includes the price of the stations."""
    from .qkd_a34 import binary_entropy as h
    out = []
    if not 0 < efficiency <= 1 or not loss_per_km > 0 or not pulses_per_second > 0 or any(not d > 0 for d in kilometres) or any(p < 1 for p in parts):
        raise ValidationError("distances, loss and pulses are positive, the efficiency is above 0 and at most 1")
    for d in kilometres:
        through = 10 ** (-loss_per_km * d / 10)
        limit = -math.log1p(-through) / math.log(2) * pulses_per_second
        for p in parts:
            one = d / p
            r = repeater([Link(efficiency * 10 ** (-loss_per_km * one / 10), 2 * one / 2e5, length=one / 2e5)] * p, memory=memory, swap_error=swap_error, trials=trials, seed=seed)
            _, x, z, y = r["pair"]
            key = max(0.0, 1 - h(float(x + y)) - h(float(z + y))) * r["rate"]
            out.append({"kilometres": d, "links": p, "key_per_second": key, "key_error": key * r["time_error"] / r["mean_time"], "without_repeater_at_most": limit, "gain": key / limit, "fidelity": r["fidelity"], "memories": r["memories"], "link_pairs": r["link_pairs"], "assumptions": r["assumptions"]})
    return out


# ------------------------------------------------------------------ routes
class LinkMap:
    """Stations and the links between them: ``LinkMap({("a", "b"): Link(...), ...})``."""

    def __init__(self, links: Mapping[tuple[str, str], Link]):
        self.links: dict[tuple[str, str], Link] = {}
        self.near: dict[str, list[str]] = {}
        for (a, b), x in links.items():
            if a == b or (a, b) in self.links or not isinstance(x, Link):
                raise ValidationError(f"{a} - {b} is not a new link between two stations")
            self.links[a, b] = self.links[b, a] = x
            self.near.setdefault(a, []).append(b)
            self.near.setdefault(b, []).append(a)

    def along(self, path: Sequence[str]) -> list[Link]:
        if len(path) < 2 or any((a, b) not in self.links for a, b in zip(path, path[1:])):
            raise ValidationError("this is not a path of links")
        return [self.links[a, b] for a, b in zip(path, path[1:])]

    def value(self, path: Sequence[str]) -> dict[str, float]:
        """Mean time until all links of a path have a pair, and the fidelity after joining them at once."""
        x = self.along(path)
        p = np.array([1.0, 0, 0, 0])
        for y in x:
            p = connect(p, y.pair)
        return {"time": first_all_ready(x), "fidelity": float(p[0])}


def best_route(net: LinkMap, start: str, end: str, *, min_fidelity: float = 0.0) -> dict[str, Any]:
    """The path with the shortest mean time whose joined pair has at least this fidelity. Optimal for links with equally likely errors and equal attempt times.

    It keeps every partial path that no other one beats in both quality and the whole distribution of its time."""
    if start == end or start not in net.near or end not in net.near:
        raise ValidationError("two different stations of the map are needed")
    if any(max(x.pair[1:]) - min(x.pair[1:]) > 1e-12 for x in net.links.values()) or len({x.attempt_time for x in net.links.values()}) != 1:
        raise ValidationError("routing needs pairs with equally likely errors and equal attempt times")
    slow = min(x.chance for x in net.links.values())
    steps = np.unique(np.round(np.geomspace(1, max(2.0, 40 / slow), 200)))
    ready = {k: 1 - (1 - x.chance) ** steps for k, x in net.links.items()}  # chance that a link is ready by then
    keep: dict[str, list] = {s: [] for s in net.near}
    heap, order, best, looked = [(0.0, 0, [start], 1.0, np.ones(len(steps)))], 1, None, 0
    need = (4 * min_fidelity - 1) / 3
    while heap:
        _, _, path, quality, done = heapq.heappop(heap)
        looked += 1
        here = path[-1]
        if any(q >= quality - 1e-15 and (d >= done - 1e-15).all() for q, d in keep[here]):
            continue
        keep[here].append((quality, done))
        if here == end:
            v = net.value(path)
            if best is None or v["time"] < best["time"]:
                best = {"path": path, **v}
            continue
        for s in net.near[here]:
            w = quality * (4 * net.links[here, s].pair[0] - 1) / 3
            if s not in path and w >= need - 1e-12:
                d = done * ready[here, s]
                heapq.heappush(heap, (float(-d.sum()), order, [*path, s], w, d))
                order += 1
    if best is None:
        raise ResourceLimitExceeded(f"no path from {start} to {end} reaches a fidelity of {min_fidelity:g}")
    return {**best, "looked_at": looked}


# ------------------------------------------------------------------ requests
@dataclass(frozen=True)
class Request:
    """``pairs`` pairs between ``a`` and ``b`` with at least ``min_fidelity``, all before ``deadline``."""

    name: str
    a: str
    b: str
    pairs: int = 1
    min_fidelity: float = 0.5
    deadline: float = math.inf
    arrives: float = 0.0


def serve(net: LinkMap, requests: Sequence[Request], *, seed: int = 0) -> dict[str, Any]:
    """Serve requests in order of arrival: choose a route, reserve its links, make pairs on every link, join them and tell both ends the correction.

    A link works for one request at a time. A request without a route, or that misses its deadline, is refused or ended, never served silently.
    ``log`` lists every step; ``check_log`` replays it."""
    if len({r.name for r in requests}) != len(requests):
        raise ValidationError("requests need different names")
    rng, free, log, results = np.random.default_rng(seed), {}, [], {}
    for r in sorted(requests, key=lambda r: (r.arrives, r.name)):
        if r.pairs < 1:
            raise ValidationError("at least one pair")
        try:
            route = best_route(net, r.a, r.b, min_fidelity=r.min_fidelity)
        except ResourceLimitExceeded as exc:
            results[r.name] = {"state": "refused", "reason": str(exc)}
            log.append((r.arrives, "refuse", r.name, None))
            continue
        hops = [tuple(sorted(h)) for h in zip(route["path"], route["path"][1:])]
        links = net.along(route["path"])
        t = max([r.arrives, *(free.get(h, 0.0) for h in hops)])
        if t >= r.deadline:  # the links are busy until then
            results[r.name] = {"state": "deadline missed", "pairs": 0, "path": route["path"], "waited": r.deadline - r.arrives, "took": 0.0, "expected_fidelity": route["fidelity"], "without_error": 0}
            log.append((max(r.arrives, r.deadline), "refuse", r.name, None))
            continue
        log.append((t, "reserve", r.name, tuple(hops)))
        begun, given, errors = t, 0, []
        while given < r.pairs:
            at = [t + rng.geometric(x.chance) * x.attempt_time for x in links]
            ready = max(at)
            if ready > r.deadline:
                t = r.deadline
                break
            frame, error = 0, 0
            for x in links:
                error ^= int(rng.choice(4, p=x.pair))
            for _ in range(len(links) - 1):
                frame ^= int(rng.integers(4))  # outcome of a Bell measurement: both ends must learn it
            given, t = given + 1, ready
            log += [*((s, "link", r.name, h) for s, h in zip(at, hops)), (ready, "deliver", r.name, (r.a, r.b, given, frame))]
            errors.append(error)
        for h in hops:
            free[h] = t
        log.append((t, "release", r.name, tuple(hops)))
        results[r.name] = {"state": "served" if given == r.pairs else "deadline missed", "pairs": given, "path": route["path"], "waited": begun - r.arrives, "took": t - begun, "expected_fidelity": route["fidelity"], "without_error": errors.count(0)}
    return {"results": results, "log": sorted(log, key=lambda x: (x[0], ("link", "deliver", "release", "refuse", "reserve").index(x[1])))}


def check_log(net: LinkMap, log: Sequence[tuple]) -> int:
    """Replay a log. Every link has one user at a time, every delivered pair used one pair of each reserved link, both ends got the same correction. Returns the number of pairs."""
    owner, stock, held, pairs, last = {}, {}, {}, 0, -math.inf
    for t, what, name, data in log:
        if t < last:
            raise ValidationError("the log goes back in time")
        last = t
        if what == "reserve":
            for h in data:
                if owner.setdefault(h, name) != name or h not in net.links:
                    raise ValidationError(f"{h} is used by {owner[h]} and {name}")
            held[name], stock[name] = data, dict.fromkeys(data, 0)
        elif what == "link":
            if owner.get(data) != name:
                raise ValidationError(f"{name} uses {data} without a reservation")
            stock[name][data] += 1
        elif what == "deliver":
            if min(stock[name].values()) < 1 or not 0 <= data[3] < 4:
                raise ValidationError(f"{name} got a pair that was never made")
            for h in stock[name]:
                stock[name][h] -= 1
            pairs += 1
        elif what == "release":
            if any(stock[name].values()):
                raise ValidationError(f"{name} left pairs behind")
            for h in held.pop(name):
                del owner[h]
    if owner:
        raise ValidationError("links were not released")
    return pairs


def share_ghz(arms: Sequence[Link]) -> dict[str, float]:
    """A centre makes |0..0> + |1..1> of all parties and sends every part through a pair of its own. Exact fidelity for pairs that are used at once."""
    if not 2 <= len(arms) <= 12:
        raise ValidationError("2 to 12 parties")
    # harmless are errors that flip all parts or none, with an even number of Z parts
    total = 0.0
    for flip in (0, 1):
        plus = math.prod(x.pair[flip] + x.pair[flip | 2] for x in arms)
        minus = math.prod(x.pair[flip] - x.pair[flip | 2] for x in arms)
        total += (plus + minus) / 2
    return {"fidelity": total, "time": first_all_ready(arms), "pairs": len(arms), "classical_bits": 2 * len(arms)}


def dense_coding(pair: Any, link: Link | None = None) -> dict[str, float | None]:
    """Two bits sent with one qubit and one stored pair: chance of both bits right, and the bits per use that good codes can reach (1 without a pair). ``time`` is the mean time to make the pair and send the qubit."""
    p = _pair(pair)
    q = p[p > 0]
    return {"both_right": float(p[0]), "bits_per_use": float(2 + q @ np.log2(q)), "without_pair": 1.0, "qubits": 1, "pairs": 1, "time": None if link is None else link.attempt_time / link.chance + link.length}


__all__ = ["werner", "connect", "density", "Memory", "purify", "Link", "first_all_ready", "repeater", "repeater_study", "LinkMap", "best_route", "Request", "serve", "check_log", "share_ghz", "dense_coding"]
