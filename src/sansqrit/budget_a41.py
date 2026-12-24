"""Error budgets of the approximate modes, known and unknown terms side by side (roadmap V2-130).

    answer = execute(circuit, "counts", shots=1000, engine="train", allow_approximate=True)
    b = error_budget(answer)
    b.known_bound, b.unknown, b.complete
    print(error_dashboard([b, error_budget("trotter", hamiltonian=h, time=1.0, steps=20)]))

A term is ``proven`` (a theorem, apart from rounding) or ``statistical`` (holds with the stated probability). Everything that
this package cannot bound is listed under ``unknown``; then ``complete`` is ``False`` and ``known_bound`` is not the whole error.
``MODES`` names every mode that has a rule. The methods in ``WITHOUT_RULE`` are approximate and have none: their budget says so.

Bounds used: Weissman et al. for the distance of measured frequencies, Hoeffding for means, Childs et al., "A Theory of Trotter
Error" (arXiv 1912.08854) for product formulas.
"""
from __future__ import annotations

import html
import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping

from .errors import ResourceLimitExceeded, ValidationError

__all__ = ["Budget", "MODES", "Term", "WITHOUT_RULE", "error_budget", "error_dashboard", "trotter_bound"]


@dataclass(frozen=True)
class Term:
    name: str
    bound: float
    kind: str  # "proven" or "statistical"
    note: str = ""
    confidence: float = 1.0


@dataclass(frozen=True)
class Budget:
    mode: str
    quantity: str
    terms: tuple[Term, ...] = ()
    unknown: tuple[str, ...] = ()

    @property
    def known_bound(self) -> float:
        return float(sum(t.bound for t in self.terms))

    @property
    def complete(self) -> bool:
        return not self.unknown

    @property
    def confidence(self) -> float:
        """Probability with which all terms hold together (union bound)."""
        return max(0.0, 1.0 - sum(1.0 - t.confidence for t in self.terms))

    def to_dict(self) -> dict[str, Any]:
        return {"mode": self.mode, "quantity": self.quantity, "terms": [asdict(t) for t in self.terms], "unknown": list(self.unknown),
                "known_bound": self.known_bound, "complete": self.complete, "confidence": self.confidence}


def _delta(delta: float) -> float:
    if not 0 < delta < 1:
        raise ValidationError("delta lies between 0 and 1")
    return delta


def _shots(shots) -> int:
    if type(shots) is not int or shots < 1:
        raise ValidationError("the number of shots must be a positive whole number")
    return shots


def _finite(value, what: str) -> float:
    if not (isinstance(value, (int, float)) and math.isfinite(value) and value >= 0):
        raise ValidationError(f"{what} must be a finite number of at least 0")
    return float(value)


def _frequencies(shots: int, width: int, delta: float) -> Term:
    """Total variation distance of the frequencies of 2^width outcomes from their probabilities."""
    if width > 1000:
        log_sets = math.inf
    elif width <= 5:
        log_sets = math.log(2.0 ** (1 << width) - 2) if width > 0 else 0.0
    else:
        log_sets = 2.0 ** width * math.log(2)
    bound = min(1.0, math.sqrt((log_sets - math.log(delta)) / (2 * shots)))
    one = math.sqrt(math.log(2 / delta) / (2 * shots))
    return Term("sampling", bound, "statistical", f"{shots} shots, {width} bits; one single outcome is within {one:.3g}", 1 - delta)


def _sampling(source=None, *, shots: int | None = None, bits: int | None = None, quantity: str = "distribution", weight: float = 1.0,
              delta: float = 0.05, origin: str = "simulator") -> Budget:
    _delta(delta)
    if isinstance(source, Mapping):
        if not source or any(type(v) is not int or v < 0 for v in source.values()):
            raise ValidationError("counts map bit strings to numbers of shots")
        shots, bits = sum(source.values()), bits or len(next(iter(source)).replace(" ", ""))
    shots = _shots(shots)
    if origin not in ("simulator", "device"):
        raise ValidationError('origin is "simulator" or "device"')
    unknown = ("errors of the device: no calibration or noise model bounds them here",) if origin == "device" else ()
    if quantity == "distribution":
        if type(bits) is not int or bits < 1:
            raise ValidationError("give the number of measured bits")
        return Budget("sampling", "total variation distance of the outcome distribution", (_frequencies(shots, bits, delta),), unknown)
    if quantity == "expectation":
        bound = _finite(weight, "weight") * math.sqrt(2 * math.log(2 / delta) / shots)
        return Budget("sampling", "expectation value", (Term("sampling", bound, "statistical", f"{shots} shots, sum of weights {weight:g}", 1 - delta),), unknown)
    raise ValidationError('quantity is "distribution" or "expectation"')


def _planner(answer, *, delta: float = 0.05) -> Budget:
    _delta(delta)
    plan = answer.plan
    terms: list[Term] = []
    if not plan.exact or answer.error_bound:
        terms.append(Term("truncation", _finite(answer.error_bound, "the error bound"), "proven", f"engine {plan.engine}: the matrix product state was cut"))
    if plan.task == "counts":
        bits = len(next(iter(answer.value)).replace(" ", ""))
        terms.append(_frequencies(sum(answer.value.values()), bits, delta))
    quantity = {"counts": "total variation distance of the outcome distribution", "expectation": "expectation value",
                "state": "state vector (2-norm)", "amplitude": "each amplitude"}[plan.task]
    return Budget("planner", quantity, tuple(terms))


def _train(source) -> Budget:
    error = _finite(source.error, "the error of the train")
    return Budget("train", "distance of the state (2-norm)", (Term("truncation", error, "proven", "sum of what the cuts removed; a normalized state is at most twice as far"),))


def _mps(engine) -> Budget:
    if not hasattr(engine, "dropped_cuts"):
        raise ValidationError("give an MPSEngine")
    if not engine.dropped_cuts:
        return Budget("mps", "distance of the state", (Term("truncation", 0.0, "proven", "no cut removed more than rounding"),))
    return Budget("mps", "distance of the state", (), (
        f"truncation: {engine.dropped_cuts} cuts removed values (summed weight {engine.dropped_weight:.3g}); this engine computes no bound, use the engine 'train'",))


def _hierarchical(engine) -> Budget:
    if engine.cutoff == 0 and engine.max_bond_dim is None:
        return Budget("hierarchical", "distance of the state", (Term("truncation", 0.0, "proven", "no limit was set"),))
    return Budget("hierarchical", "distance of the state", (), ("truncation: a limit is set and this engine does not record what it removed",))


def _noise(result=None, *, delta: float = 0.05, bits: int | None = None) -> Budget:
    """A result of a noise simulation: a mapping with ``counts`` or ``shots`` when paths were sampled, else exact."""
    _delta(delta)
    terms: tuple[Term, ...] = ()
    if isinstance(result, Mapping) and ("counts" in result or "shots" in result):
        counts = result.get("counts")
        shots = sum(counts.values()) if counts else result.get("shots")
        width = bits or (len(next(iter(counts)).replace(" ", "")) if counts else None)
        if not width:
            raise ValidationError("give the number of measured bits")
        terms = (_frequencies(_shots(shots), width, delta),)
    return Budget("noise", "total variation distance to the noise model", terms, ("whether the noise model describes a device",))


def trotter_bound(hamiltonian, time: float, *, steps: int = 1, order: int = 1, max_terms: int = 400) -> float:
    """Upper limit of the operator-norm error of the product formula of order 1 or 2, from commutators of the Pauli terms."""
    if order not in (1, 2) or type(steps) is not int or steps < 1 or not math.isfinite(time):
        raise ValidationError("order is 1 or 2, steps a positive whole number and time a finite number")
    terms = [(label, abs(c)) for label, c in hamiltonian.terms.items() if set(label) - {"I"} and c]
    if len(terms) > max_terms:
        raise ResourceLimitExceeded(f"the bound is computed for at most {max_terms} terms")
    codes = []
    for label, _ in terms:
        x = sum(1 << k for k, p in enumerate(label) if p in "XY")
        z = sum(1 << k for k, p in enumerate(label) if p in "ZY")
        codes.append((x, z))

    def anti(a, b) -> bool:
        return bool((bin(a[0] & b[1]).count("1") + bin(a[1] & b[0]).count("1")) & 1)

    def total(sequence) -> float:
        first = second = third = 0.0
        for g, (code, weight) in enumerate(sequence):
            later = sequence[g + 1:]
            hit = [(c, w) for c, w in later if anti(c, code)]
            first += 2 * weight * sum(w for _, w in hit)
            if order == 2:
                for c, w in hit:  # [H_a, [H_b, H_g]] with a, b after g
                    product = (c[0] ^ code[0], c[1] ^ code[1])
                    second += 4 * weight * w * sum(wa for ca, wa in later if anti(ca, product))
                    third += 4 * weight * weight * w if anti(code, product) else 0.0  # [H_g, [H_g, H_b]]
        if order == 1:
            return time * time / (2 * steps) * first
        return abs(time) ** 3 / steps ** 2 * (second / 12 + third / 24)

    sequence = [(c, w) for c, (_, w) in zip(codes, terms)]
    return max(total(sequence), total(sequence[::-1]))  # holds whichever end of the list is applied first


def _trotter(source=None, *, hamiltonian=None, time: float = 1.0, steps: int = 1, order: int = 1) -> Budget:
    h = hamiltonian if hamiltonian is not None else source
    bound = trotter_bound(h, time, steps=steps, order=order)
    return Budget("trotter", "operator norm of the evolution", (Term("product formula", bound, "proven", f"order {order}, {steps} steps, commutator bound"),))


def _synthesis(errors) -> Budget:
    values = [_finite(e, "every gate error") for e in errors]
    return Budget("synthesis", "operator norm up to a global phase", (Term("gate approximation", float(sum(values)), "proven", f"sum over {len(values)} approximated gates"),))


def _extrapolation(result) -> Budget:
    half = 1.959964 * _finite(result["standard_error"], "standard_error")
    return Budget("extrapolation", "expectation value", (Term("sampling", half, "statistical", "normal approximation of the mean", 0.95),),
                  ("bias of the extrapolation: the dependence on the noise is assumed, not known",))


def _cancellation(result) -> Budget:
    half = 1.959964 * _finite(result["cancelled_error"], "cancelled_error")
    return Budget("cancellation", "expectation value", (Term("sampling", half, "statistical", "normal approximation of the mean", 0.95),),
                  ("difference between the assumed and the true noise",))


def _cutting(result) -> Budget:
    bound = _finite(result["conservative_error_radius"], "conservative_error_radius")
    return Budget("cutting", "expectation value", (Term("sampling", bound, "statistical", "both fragments together", result["confidence"]),))


def _lowrank(form) -> Budget:
    if hasattr(form, "error_bound"):
        return Budget("low-rank", "Frobenius norm", (Term("truncation", _finite(form.error_bound, "error_bound"), "proven", type(form).__name__),))
    if hasattr(form, "sampled_error"):
        return Budget("low-rank", "Frobenius norm", (), (f"only some entries were compared (sampled error {form.sampled_error:.3g}); this is no bound",))
    raise ValidationError("give a compressed form that has error_bound or sampled_error")


MODES = {"planner": _planner, "sampling": _sampling, "train": _train, "mps": _mps, "hierarchical": _hierarchical, "noise": _noise,
         "trotter": _trotter, "synthesis": _synthesis, "extrapolation": _extrapolation, "cancellation": _cancellation, "cutting": _cutting,
         "low-rank": _lowrank}
WITHOUT_RULE = {"grid-tensor-network": "lattice_a33: tree and grid tensor networks",
                "stabilizer-sum-sampled": "magic_a33: a random choice of stabilizer terms",
                "photon-cutoff": "light_a33: a cutoff of the photon number"}
_BY_TYPE = {"Answer": "planner", "Train": "train", "MovingTrain": "train", "StabilizerTrain": "train", "MPSEngine": "mps",
            "HierarchicalTensorEngine": "hierarchical", "TreeTensor": "low-rank", "CrossTrain": "low-rank", "HMatrix": "low-rank", "HSS": "low-rank"}


def error_budget(what: Any, *args: Any, **options: Any) -> Budget:
    """``what`` is a result or engine of this package, or the name of a mode followed by what it needs."""
    if isinstance(what, str):
        if what in WITHOUT_RULE:
            return Budget(what, "not defined", (), (f"no error rule for this method ({WITHOUT_RULE[what]})",))
        if what not in MODES:
            raise ValidationError(f"there is no mode {what!r}; known are {sorted(MODES)} and, without a rule, {sorted(WITHOUT_RULE)}")
        return MODES[what](*args, **options)
    mode = _BY_TYPE.get(type(what).__name__)
    if mode is None:
        raise ValidationError(f"{type(what).__name__} does not say which mode made it; give the mode by name, for example error_budget('noise', result)")
    return MODES[mode](what, *args, **options)


def error_dashboard(budgets: Iterable[Budget], *, format: str = "text") -> str:
    """One table of all budgets; every unknown term has its own line."""
    budgets = list(budgets)
    if not budgets or not all(isinstance(b, Budget) for b in budgets):
        raise ValidationError("give a list of budgets")
    if format not in ("text", "html"):
        raise ValidationError('format is "text" or "html"')
    rows = []
    for b in budgets:
        rows += [(b.mode, b.quantity, t.name, f"{t.bound:.4g}", t.kind + (f" ({t.confidence:.0%})" if t.confidence < 1 else ""), t.note) for t in b.terms]
        rows += [(b.mode, b.quantity, "UNKNOWN", "?", "unknown", u) for u in b.unknown]
        total = f"{b.known_bound:.4g}" if b.complete else f"at least {b.known_bound:.4g} + unknown"
        rows.append((b.mode, b.quantity, "TOTAL", total, "complete" if b.complete else "INCOMPLETE", ""))
    head = ("mode", "quantity", "term", "bound", "kind", "note")
    if format == "html":
        def line(cells, tag):
            return "<tr>" + "".join(f"<{tag}>{html.escape(str(c))}</{tag}>" for c in cells) + "</tr>"
        return ("<!doctype html><meta charset=\"utf-8\"><title>Error budgets</title><style>body{font:14px sans-serif}td,th{border:1px solid #999;padding:4px 8px}"
                "table{border-collapse:collapse}</style><h1>Error budgets</h1><table>" + line(head, "th") + "".join(line(r, "td") for r in rows) + "</table>")
    widths = [max(len(str(r[k])) for r in (head, *rows)) for k in range(5)]
    return "\n".join("  ".join(str(c).ljust(w) for c, w in zip(r, widths)) + "  " + r[5] for r in (head, *rows))
