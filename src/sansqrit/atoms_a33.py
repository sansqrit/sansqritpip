"""Neutral atoms: programs that shine light on all atoms at once, and gates between atoms that are moved next to each other.

Units: micrometres, microseconds, and angular frequencies in rad/us. The energy of a program is

    H = amplitude/2 sum (cos(phase) X - sin(phase) Y) - detuning sum n + sum C6 / distance^6 n n,      n = 1 for an excited (Rydberg) atom.

This is not a gate circuit: ``AtomProgram`` has no qubit gates, and gate circuits are refused here. The digital side (``MoveProfile``) works on
circuits of one-qubit gates and CZ only. Everything is a model; ``AtomLimits`` are values of the caller, not of a current device.
"""
from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR

#: van der Waals coefficient in rad/us um^6 for the 70S state of rubidium, as used by the Amazon Braket simulator
C6_RUBIDIUM_70S = 5.42e6


def blockade_radius(amplitude: float, c6: float = C6_RUBIDIUM_70S) -> float:
    """Distance at which the interaction equals the amplitude of the light. Closer atoms are hardly ever excited together."""
    if not amplitude > 0 or not c6 > 0:
        raise ValidationError("amplitude and c6 must be positive")
    return (c6 / amplitude) ** (1 / 6)


def arrangement(kind: str, size: int, spacing: float) -> np.ndarray:
    """Positions: ``chain`` (size atoms), ``ring`` (size atoms), ``square`` or ``triangle`` (size by size atoms), ``honeycomb`` (size by size cells of two atoms)."""
    if type(size) is not int or not 1 <= size <= 100 or not spacing > 0:
        raise ValidationError("size is 1 to 100 and spacing positive")
    i, j = (x.ravel() for x in np.meshgrid(np.arange(size), np.arange(size), indexing="ij"))
    if kind == "chain":
        return np.stack([spacing * np.arange(size), np.zeros(size)], axis=1)
    if kind == "ring":
        a, r = 2 * np.pi * np.arange(size) / size, spacing / (2 * math.sin(math.pi / size)) if size > 1 else 0.0
        return r * np.stack([np.cos(a), np.sin(a)], axis=1)
    if kind == "square":
        return spacing * np.stack([i, j], axis=1).astype(float)
    if kind == "triangle":
        return spacing * np.stack([i + 0.5 * j, math.sqrt(0.75) * j], axis=1)
    if kind == "honeycomb":
        a, b = math.sqrt(3) * np.array([1.0, 0.0]), math.sqrt(3) * np.array([0.5, math.sqrt(0.75)])
        cells = i[:, None] * a + j[:, None] * b
        return spacing * np.concatenate([cells, cells + (a + b) / 3])
    raise ValidationError("kind must be chain, ring, square, triangle or honeycomb")


@dataclass(frozen=True)
class AtomLimits:
    """What a machine allows. The defaults are those of the Amazon Braket simulator, which are wider than those of a real device."""

    width: float = 100.0
    height: float = 100.0
    closest: float = 4.0
    longest: float = 20.0
    max_amplitude: float = 25.0
    max_detuning: float = 125.0
    max_amplitude_slope: float = math.inf
    max_detuning_slope: float = math.inf
    max_atoms: int = 256


@dataclass
class AtomProgram:
    """Atoms at ``positions`` and light that changes on straight lines: ``amplitude`` and ``detuning`` are lists of (time, value), ``phase`` jumps at its times."""

    positions: Any
    amplitude: list[tuple[float, float]]
    detuning: list[tuple[float, float]]
    phase: list[tuple[float, float]] = field(default_factory=lambda: [(0.0, 0.0)])
    c6: float = C6_RUBIDIUM_70S

    def __post_init__(self):
        self.positions = np.asarray(self.positions, float)
        if self.positions.ndim != 2 or self.positions.shape[1] != 2 or not len(self.positions) or not np.isfinite(self.positions).all():
            raise ValidationError("positions are pairs of numbers")
        for name in ("amplitude", "detuning", "phase"):
            line = [(float(t), float(v)) for t, v in getattr(self, name)]
            if not line or line[0][0] != 0 or any(b[0] <= a[0] for a, b in zip(line, line[1:])) or not np.isfinite(line).all():
                raise ValidationError(f"{name} is a list of (time, value) that starts at time 0 with growing times")
            setattr(self, name, line)
        if self.amplitude[-1][0] != self.detuning[-1][0] or self.amplitude[-1][0] <= 0 or self.phase[-1][0] > self.duration or min(v for _, v in self.amplitude) < 0 or not self.c6 > 0:
            raise ValidationError("amplitude and detuning end at the same time, amplitudes are not negative and c6 is positive")

    @property
    def duration(self) -> float:
        return self.amplitude[-1][0]

    @property
    def atoms(self) -> int:
        return len(self.positions)

    def light(self, t: float) -> tuple[float, float, float]:
        """Amplitude, detuning and phase at time t."""
        a, d = (float(np.interp(t, *zip(*line))) for line in (self.amplitude, self.detuning))
        return a, d, [v for s, v in self.phase if s <= t][-1]

    def distances(self) -> np.ndarray:
        gap = self.positions[:, None] - self.positions[None]
        return np.sqrt((gap**2).sum(axis=2))

    def problems(self, limits: AtomLimits = AtomLimits()) -> list[str]:
        """Every reason why a machine with these limits refuses the program."""
        out, low, high = [], self.positions.min(axis=0), self.positions.max(axis=0)
        if self.atoms > limits.max_atoms:
            out.append(f"{self.atoms} atoms, at most {limits.max_atoms}")
        if (high - low > np.array([limits.width, limits.height]) + 1e-9).any():
            out.append(f"the atoms need {high[0] - low[0]:g} by {high[1] - low[1]:g} um, at most {limits.width:g} by {limits.height:g}")
        r = self.distances() + np.diag(np.full(self.atoms, np.inf))
        for a, b in zip(*np.nonzero(np.triu(r < limits.closest - 1e-9))):
            out.append(f"atoms {a} and {b} are {r[a, b]:.3g} um apart, at least {limits.closest:g}")
        if self.duration > limits.longest + 1e-9:
            out.append(f"the program takes {self.duration:g} us, at most {limits.longest:g}")
        for name, line, top, slope in (("amplitude", self.amplitude, limits.max_amplitude, limits.max_amplitude_slope), ("detuning", self.detuning, limits.max_detuning, limits.max_detuning_slope)):
            if max(abs(v) for _, v in line) > top + 1e-9:
                out.append(f"the {name} reaches {max(abs(v) for _, v in line):g} rad/us, at most {top:g}")
            steep = max((abs(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(line, line[1:])), default=0)
            if steep > slope * (1 + 1e-9):
                out.append(f"the {name} changes by {steep:.4g} rad/us^2, at most {slope:g}")
        if self.amplitude[0][1] != 0 or self.amplitude[-1][1] != 0:
            out.append("the amplitude must start and end at 0")
        return out

    def to_json(self) -> str:
        return json.dumps({"schema": "sansqrit.atoms/1", "positions": self.positions.tolist(), "amplitude": self.amplitude, "detuning": self.detuning, "phase": self.phase, "c6": self.c6})

    @classmethod
    def from_json(cls, text: str) -> "AtomProgram":
        try:
            d = json.loads(text)
            if set(d) != {"schema", "positions", "amplitude", "detuning", "phase", "c6"} or d.pop("schema") != "sansqrit.atoms/1":
                raise ValueError
            return cls(**d)
        except (ValueError, TypeError) as exc:
            raise ValidationError("this is not an atom program") from exc

    def to_braket(self) -> Any:
        """The same program for the Amazon Braket SDK (needs ``pip install amazon-braket-sdk``). Nothing is sent.

        The phase has the sign of Amazon's description of the device. Their local simulator (1.128) uses the opposite sign; for a program
        whose phase changes, give the simulator the negative phase."""
        try:
            from braket.ahs import AnalogHamiltonianSimulation, AtomArrangement, DrivingField
            from braket.timings import TimeSeries
        except ImportError as exc:
            raise FeatureNotAvailableError("this needs the package amazon-braket-sdk") from exc
        from decimal import Decimal

        def series(line, unit):
            s = TimeSeries()
            for t, v in line:
                s.put(Decimal(repr(t)) * Decimal("1e-6"), Decimal(repr(v)) * Decimal(unit))
            return s
        register = AtomArrangement()
        for x, y in self.positions.tolist():
            register.add((Decimal(repr(x)) * Decimal("1e-6"), Decimal(repr(y)) * Decimal("1e-6")))
        phase = self.phase + ([(self.duration, self.phase[-1][1])] if self.phase[-1][0] < self.duration else [])
        return AnalogHamiltonianSimulation(register=register, hamiltonian=DrivingField(amplitude=series(self.amplitude, "1e6"), detuning=series(self.detuning, "1e6"), phase=series(phase, "1")))


class AtomModel:
    """The Hamiltonian of a program on all states, or without states that excite two atoms closer than ``blockade``. Bit k of a state is atom k."""

    def __init__(self, program: AtomProgram, *, blockade: float = 0.0, max_states: int = 1 << 16):
        if isinstance(program, CircuitIR):
            raise FeatureNotAvailableError("gate circuits do not run on this analog model; see MoveProfile")
        n, r = program.atoms, program.distances()
        if n > 30:
            raise ResourceLimitExceeded("the model covers at most 30 atoms")
        near = [sum(1 << b for b in range(n) if b != a and r[a, b] < blockade) for a in range(n)]
        states = [0]
        for a in range(n):
            states += [s | 1 << a for s in states if not s & near[a]]
            if len(states) > max_states:
                raise ResourceLimitExceeded(f"more than {max_states} states; use fewer atoms or a larger blockade distance")
        self.program, self.n = program, n
        self.states = np.sort(np.array(states, np.int64))
        bits = (self.states[:, None] >> np.arange(n)) & 1
        with np.errstate(divide="ignore"):
            v = np.where(r > 0, program.c6 / np.where(r > 0, r, 1) ** 6, 0.0)
        self.energy = np.einsum("si,ij,sj->s", bits, np.triu(v), bits)
        self.excited, rows, cols = bits.sum(axis=1).astype(float), [], []
        for a in range(n):
            down = np.nonzero(bits[:, a] == 1)[0]
            rows.append(down)
            cols.append(np.searchsorted(self.states, self.states[down] ^ (1 << a)))
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        self.up = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), (len(states),) * 2)
        self._down = self.up.T.tocsr()

    def hamiltonian(self, amplitude: float, detuning: float, phase: float = 0.0) -> sp.csr_matrix:
        x = amplitude / 2 * (np.exp(-1j * phase) * self.up + np.exp(1j * phase) * self._down)
        return (x + sp.diags(self.energy - detuning * self.excited)).tocsr()

    def spectrum(self, amplitude: float, detuning: float, count: int = 6) -> np.ndarray:
        """Lowest energies for light that does not change."""
        h = self.hamiltonian(amplitude, detuning)
        if h.shape[0] <= 1500:
            return np.linalg.eigvalsh(h.toarray())[:count]
        from scipy.sparse.linalg import eigsh
        return np.sort(eigsh(h, k=count, which="SA", return_eigenvectors=False))

    def run(self, *, steps: int = 200) -> np.ndarray:
        """State after the program, starting with all atoms at rest. The error falls with the square of ``steps``."""
        if type(steps) is not int or not 1 <= steps <= 100_000:
            raise ValidationError("1 to 100,000 steps")
        p, v, small = self.program, np.zeros(len(self.states), complex), len(self.states) <= 256
        if not small and self.energy.max() * p.duration > 1e6:
            raise ResourceLimitExceeded("atoms this close have interactions too strong for this method; give a blockade distance")
        v[0] = 1
        marks = sorted({0.0, p.duration, *(t for line in (p.amplitude, p.detuning, p.phase) for t, _ in line)})
        for a, b in zip(marks, marks[1:]):
            count = max(1, round(steps * (b - a) / p.duration))
            dt = (b - a) / count
            for k in range(count):
                h = self.hamiltonian(*p.light(a + (k + 0.5) * dt))
                if small:
                    e, u = np.linalg.eigh(h.toarray())
                    v = u @ (np.exp(-1j * dt * e) * (u.conj().T @ v))
                else:
                    v = expm_multiply(-1j * dt * h, v)
        return v

    def densities(self, state: np.ndarray) -> np.ndarray:
        """Chance of finding each atom excited."""
        return ((self.states[:, None] >> np.arange(self.n)) & 1).T @ np.abs(state) ** 2

    def sample(self, state: np.ndarray, shots: int, *, seed: int = 0) -> dict[str, int]:
        """Counts of patterns, atom 0 on the left, 1 for an excited atom."""
        p = np.abs(state) ** 2
        drawn = np.random.default_rng(seed).multinomial(shots, p / p.sum())
        return {"".join(str(int(s) >> k & 1) for k in range(self.n)): int(c) for s, c in zip(self.states, drawn) if c}


def largest_set(program: AtomProgram, radius: float) -> int:
    """Size of the largest group of atoms of which no two are closer than ``radius`` (exact, up to 40 atoms)."""
    r, n = program.distances(), program.atoms
    if n > 40:
        raise ResourceLimitExceeded("at most 40 atoms")
    near = [sum(1 << b for b in range(n) if b != a and r[a, b] < radius) for a in range(n)]

    def best(left: int) -> int:
        if not left:
            return 0
        a = max((k for k in range(n) if left >> k & 1), key=lambda k: (near[k] & left).bit_count())
        if not near[a] & left:
            return left.bit_count()
        return max(1 + best(left & ~near[a] & ~(1 << a)), best(left & ~(1 << a)))
    return best((1 << n) - 1)


def independent_set_program(positions: Any, *, amplitude: float = 15.0, detuning: float = 30.0, duration: float = 4.0) -> AtomProgram:
    """Slowly turn the light so that as many atoms as possible end excited, with no two inside the blockade distance.

    Excited atoms repel each other beyond that distance as well. Where many wanted pairs are only a little farther apart, the atoms may
    settle on a smaller group: compare with ``largest_set``."""
    rise = 0.1 * duration
    return AtomProgram(positions, [(0, 0), (rise, amplitude), (duration - rise, amplitude), (duration, 0)], [(0, -detuning), (rise, -detuning), (duration - rise, detuning), (duration, detuning)])


def fill(loaded: Sequence[int], sites: Any, targets: Sequence[int]) -> dict[str, Any]:
    """Traps are filled at random. Move atoms from filled sites to the wanted ones with the smallest sum of squared distances; paths then do not cross."""
    from scipy.optimize import linear_sum_assignment
    sites = np.asarray(sites, float)
    if len(set(loaded)) != len(loaded) or len(set(targets)) != len(targets) or not all(0 <= s < len(sites) for s in (*loaded, *targets)):
        raise ValidationError("loaded and targets are different site numbers")
    if len(loaded) < len(targets):
        raise ResourceLimitExceeded(f"{len(loaded)} atoms cannot fill {len(targets)} sites; load again")
    cost = ((sites[list(loaded)][:, None] - sites[list(targets)][None]) ** 2).sum(axis=2)
    a, b = linear_sum_assignment(cost)
    moves = [(loaded[i], targets[j]) for i, j in zip(a, b) if loaded[i] != targets[j]]
    return {"moves": moves, "distance": float(sum(math.sqrt(cost[i, j]) for i, j in zip(a, b))), "unused": sorted(set(loaded) - {loaded[i] for i in a})}


# ------------------------------------------------------------------ gates with atoms that move
@dataclass(frozen=True)
class MoveProfile:
    """A machine that holds each qubit on a site of a grid (``rows`` by ``columns``, ``spacing`` um) and moves atoms with one grid of light beams.

    Atoms moved together keep their order in x and in y and never share a beam that has to split. A CZ pulse hits all pairs closer than ``radius``.
    Without ``validated`` nothing is compiled: a profile must first be checked by the person who knows the machine."""

    rows: int
    columns: int
    spacing: float = 10.0
    radius: float = 3.0
    beside: float = 2.0
    validated: bool = False

    def __post_init__(self):
        if min(self.rows, self.columns) < 1 or self.rows * self.columns > 10_000 or not 0 < self.beside < self.radius < (self.spacing - self.beside):
            raise ValidationError("a grid with 0 < beside < radius < spacing - beside is needed")

    def site(self, q: int) -> tuple[float, float]:
        return self.spacing * (q % self.columns), self.spacing * (q // self.columns)


_ALONE = {"I", "X", "Y", "Z", "H", "S", "Sdg", "T", "Tdg", "SX", "SXdg", "Rx", "Ry", "Rz", "Phase", "U1", "U2", "U3"}


def _together(a: tuple, b: tuple) -> bool:
    """Can one grid of beams make both moves? The order of starts and of ends must be the same in x and in y."""
    return all(np.sign(a[0][k] - b[0][k]) == np.sign(a[1][k] - b[1][k]) for k in (0, 1))


def compile_moves(circuit: CircuitIR, profile: MoveProfile) -> list[dict[str, Any]]:
    """Steps ``gate`` (one-qubit gates), ``move`` (atoms fetched to their partners), ``pulse`` (CZ on the listed pairs) and ``return``.

    Accepts one-qubit gates, CZ and CNOT; anything else is refused by name."""
    if isinstance(circuit, AtomProgram):
        raise FeatureNotAvailableError("this is an analog program; it has no gates to compile")
    if not profile.validated:
        raise FeatureNotAvailableError("this profile has not been validated; no moves are made for unknown machines")
    if circuit.n_qubits > profile.rows * profile.columns:
        raise ResourceLimitExceeded(f"{circuit.n_qubits} qubits do not fit on {profile.rows * profile.columns} sites")
    work: list[tuple[str, tuple[int, ...], tuple[Any, ...]]] = []
    for k, i in enumerate(circuit):
        if i.name == "barrier":
            continue
        if not i.is_gate or i.condition is not None or i.name not in _ALONE | {"CZ", "CNOT"}:
            raise FeatureNotAvailableError(f"instruction {k} ({i.name}) is not supported by this machine: use one-qubit gates, CZ and CNOT")
        if i.name == "CNOT":
            work += [("H", (i.qubits[1],), ()), ("CZ", i.qubits, ()), ("H", (i.qubits[1],), ())]
        else:
            work.append((i.name, i.qubits, i.params))
    steps: list[dict[str, Any]] = []
    while work:
        busy, singles, pairs, later = set(), [], [], []
        for g in work:  # one-qubit gates that can run now
            (later if g[0] == "CZ" or busy & set(g[1]) else singles).append(g)
            if later and later[-1] is g:
                busy |= set(g[1])
        busy, work = set(), []
        for g in later:  # then all CZ whose qubits are free and whose moves fit together
            a, b = g[1][0], g[1][-1]
            move = (profile.site(a), (profile.site(b)[0] + profile.beside, profile.site(b)[1]))
            if g[0] == "CZ" and not busy & {a, b} and all(_together(move, m) for _, _, m in pairs):
                pairs.append((a, b, move))
            else:
                work.append(g)
            busy |= {a, b}
        if singles:
            steps.append({"do": "gate", "gates": singles})
        if pairs:
            moves = [{"qubit": a, "from": m[0], "to": m[1]} for a, _, m in pairs]
            steps += [{"do": "move", "moves": moves}, {"do": "pulse", "pairs": [(a, b) for a, b, _ in pairs]}, {"do": "return", "moves": [{"qubit": m["qubit"], "from": m["to"], "to": m["from"]} for m in moves]}]
    return steps


def check_moves(steps: Sequence[dict[str, Any]], qubits: int, profile: MoveProfile) -> CircuitIR:
    """Replay the steps with positions only. Every pulse must hit exactly the listed pairs, every joint move must be possible. Returns the circuit that was really run."""
    at = {q: profile.site(q) for q in range(qubits)}
    out = CircuitIR(qubits)
    for k, s in enumerate(steps):
        if s["do"] == "gate":
            for name, qs, params in s["gates"]:
                out.append(name, list(qs), list(params))
        elif s["do"] in ("move", "return"):
            ms = s["moves"]
            if any(at[m["qubit"]] != m["from"] for m in ms) or any(not _together((a["from"], a["to"]), (b["from"], b["to"])) for i, a in enumerate(ms) for b in ms[:i]):
                raise ValidationError(f"step {k}: these moves cannot be made together")
            for m in ms:
                at[m["qubit"]] = m["to"]
        elif s["do"] == "pulse":
            x = np.array([at[q] for q in range(qubits)])
            r = np.sqrt(((x[:, None] - x[None]) ** 2).sum(axis=2))
            hit = {(int(a), int(b)) for a, b in zip(*np.nonzero(np.triu(r < profile.radius, 1)))}
            if hit != {tuple(sorted(p)) for p in s["pairs"]}:
                raise ValidationError(f"step {k}: the pulse hits {sorted(hit)}, wanted are {sorted(s['pairs'])}")
            for a, b in s["pairs"]:
                out.append("CZ", [a, b])
        else:
            raise ValidationError(f"step {k}: unknown step")
    if any(at[q] != profile.site(q) for q in at):
        raise ValidationError("an atom did not return")
    return out


__all__ = ["C6_RUBIDIUM_70S", "blockade_radius", "arrangement", "AtomLimits", "AtomProgram", "AtomModel", "largest_set", "independent_set_program", "fill", "MoveProfile", "compile_moves", "check_moves"]
