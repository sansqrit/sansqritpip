"""Resource estimates with ranges, shot budgets with a stated confidence, and a business case that counts every cost."""
from __future__ import annotations

import math
from typing import Any, Mapping

from .errors import ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR

_ROTATIONS = {"Rx": 1, "Ry": 1, "Rz": 1, "Phase": 1, "U1": 1, "RXX": 1, "RYY": 1, "RZZ": 1, "RZX": 1}
_CONTROLLED = {"CRx": (0.5, -0.5), "CRy": (0.5, -0.5), "CRz": (0.5, -0.5), "CP": (0.5, 0.5, -0.5)}
_T_GATES = {"T": 1, "Tdg": 1, "Toffoli": 7, "CCZ": 7, "Fredkin": 7}
_CLIFFORD = {"I", "X", "Y", "Z", "H", "S", "Sdg", "SX", "SXdg", "CNOT", "CZ", "CY", "SWAP", "iSWAP", "ECR", "DCX", "MS"}

ASSUMPTIONS = (
    "each arbitrary rotation costs 3 log2(1/e) T gates (low, nominal; Ross and Selinger, typical case) or 10 + 4 log2(1/e) (high; Selinger), with the allowed error split evenly over the rotations",
    "a Toffoli, CCZ or Fredkin gate costs 7 T gates; Clifford gates cost no time of their own",
    "T gates are carried out one after another, each in d code cycles, on Litinski's fast data block of 2n + sqrt(8n) + 1 tiles with 2 d^2 physical qubits per tile",
    "a tile fails with probability prefactor * (p / threshold)^((d + 1) / 2) per code cycle; prefactor 0.1 and threshold 0.01 are planning values, not measurements",
    "half of the failure budget is for the data block, half for the magic states; 15-to-1 factories as in magic_state_plan",
    "decoding, classical control and idle time between shots are not counted",
)


def logical_counts(circuit: CircuitIR) -> dict[str, int]:
    """Qubits, T gates and arbitrary rotations of a bound program after rewriting other gates as CNOT and U3."""
    from .synthesis_a22 import lower_to_cnot
    if not circuit.is_bound():
        raise ValidationError("bind every parameter first")
    t = rotations = clifford = 0

    def angle(x: float) -> None:
        nonlocal t, rotations, clifford
        eighths = x / (math.pi / 4)
        if abs(eighths - round(eighths)) > 1e-9:
            rotations += 1
        elif round(eighths) % 2:
            t += 1
        else:
            clifford += 1

    def count(ins) -> None:
        nonlocal t, clifford
        p = ins.numeric_params()
        if ins.name in _T_GATES:
            t += _T_GATES[ins.name]
        elif ins.name in _CLIFFORD:
            clifford += 1
        elif ins.name in _ROTATIONS:
            angle(p[0])
        elif ins.name in _CONTROLLED:
            for f in _CONTROLLED[ins.name]:
                angle(f * p[0])
        elif ins.name == "U3":
            if abs(math.sin(p[0])) < 1e-12:  # a Clifford turn between two z-rotations: they join into one
                angle(p[1] + p[2] if math.cos(p[0]) > 0 else p[1] - p[2])
            else:
                for x in p:
                    angle(x)
        else:
            one = CircuitIR(len(ins.qubits))
            one.append(ins.name, range(len(ins.qubits)), ins.params, matrix=ins.matrix)
            for i in lower_to_cnot(one):
                count(i)
    for ins in circuit:
        if ins.is_gate:
            count(ins)
    return {"qubits": circuit.n_qubits, "t_gates": t, "rotations": rotations, "clifford_gates": clifford, "measurements": sum(len(i.qubits) for i in circuit if i.name == "measure"), "depth": circuit.depth()}


def shot_budget(precision: float, *, value_range: tuple[float, float] = (-1.0, 1.0), variance: float | None = None, failure_probability: float = 0.05) -> dict[str, Any]:
    """Shots so that the mean of independent results is within ``precision`` except with ``failure_probability``.

    Uses Hoeffding's inequality, and Bernstein's if an upper bound on the variance is given and helps. Both hold for any
    distribution within ``value_range``. Bias from noise is not reduced by more shots.
    """
    low, high = value_range
    if not all(math.isfinite(x) for x in (precision, low, high)) or precision <= 0 or high <= low or not 0 < failure_probability < 1:
        raise ValidationError("need a positive precision, a range with low < high and a failure probability between 0 and 1")
    width, log = high - low, math.log(2 / failure_probability)
    shots, rule = math.ceil(log * width ** 2 / (2 * precision ** 2)), "Hoeffding"
    if variance is not None:
        if not 0 <= variance <= width ** 2 / 4 + 1e-12:
            raise ValidationError("the variance must be between 0 and a quarter of the squared range")
        other = math.ceil(log * (2 * variance + 2 * width * precision / 3) / precision ** 2)
        if other < shots:
            shots, rule = other, "Bernstein"
    return {"shots": shots, "rule": rule, "precision": precision, "failure_probability": failure_probability, "value_range": [low, high], "variance_bound": variance}


def _scenario(counts, p, cycle, per_rotation, budget, threshold, prefactor) -> dict[str, Any]:
    from .qec_a22 import magic_state_plan
    n = counts["qubits"]
    t = counts["t_gates"] + math.ceil(counts["rotations"] * per_rotation)
    tiles = 2 * n + math.ceil(math.sqrt(8 * n)) + 1
    steps = max(t, 1)
    for d in range(3, 103, 2):
        failure = tiles * steps * d * prefactor * (p / threshold) ** ((d + 1) / 2)
        if failure <= budget / 2:
            break
    else:
        raise ResourceLimitExceeded("no code distance up to 101 meets the failure budget; the physical error is too close to the threshold")
    data = tiles * 2 * d * d
    magic = magic_state_plan(t, physical_error=p, failure_budget=budget / 2, runtime_cycles=steps * d, cycle_seconds=cycle, threshold=threshold, prefactor=prefactor) if t else None
    factories = magic["physical_qubits"] if magic else 0
    return {"physical_error": p, "cycle_seconds": cycle, "t_gates": t, "code_distance": d, "tiles": tiles, "data_qubits": data, "factories": magic["factories"] if magic else 0, "factory_qubits": factories,
            "physical_qubits": data + factories, "seconds_per_shot": steps * d * cycle, "data_failure": failure}


def estimate_resources(circuit: CircuitIR, *, synthesis_error: float = 1e-3, failure_budget: float = 0.01, physical_error: tuple[float, float, float] = (5e-4, 1e-3, 2e-3),
                       cycle_seconds: tuple[float, float, float] = (5e-7, 1e-6, 2e-6), precision: float | None = None, value_range: tuple[float, float] = (-1.0, 1.0), variance: float | None = None,
                       shots: int = 1, threshold: float = 0.01, prefactor: float = 0.1) -> dict[str, Any]:
    """Logical counts and a low, nominal and high estimate of physical qubits and time on a surface code.

    The three values of ``physical_error`` and ``cycle_seconds`` describe an optimistic, expected and pessimistic machine.
    The range reflects these inputs and the cost of rotations. It is not a confidence interval, and no device was measured.
    """
    for name, x in (("physical_error", physical_error), ("cycle_seconds", cycle_seconds)):
        if len(x) != 3 or not 0 < x[0] <= x[1] <= x[2] or not math.isfinite(x[2]):
            raise ValidationError(f"{name} needs three positive values from optimistic to pessimistic")
    if physical_error[2] >= threshold or not 0 < synthesis_error < 1 or not 0 < failure_budget < 1 or type(shots) is not int or shots < 1:
        raise ValidationError("physical errors must be below the threshold, budgets between 0 and 1, and shots positive")
    counts = logical_counts(circuit)
    share = synthesis_error / max(counts["rotations"], 1)
    typical, worst = 3 * math.log2(1 / share), 10 + 4 * math.log2(1 / share)
    rows = {name: _scenario(counts, p, c, r, failure_budget, threshold, prefactor) for name, p, c, r in zip(("low", "nominal", "high"), physical_error, cycle_seconds, (typical, typical, worst))}
    budget = shot_budget(precision, value_range=value_range, variance=variance) if precision is not None else None
    runs = budget["shots"] if budget else shots
    for r in rows.values():
        r["seconds"] = r["seconds_per_shot"] * runs
    return {"logical": {**counts, "error_per_rotation": share if counts["rotations"] else None}, "physical": rows, "shots": runs, "shot_budget": budget, "failure_budget": failure_budget,
            "range": {k: [rows["low"][k], rows["high"][k]] for k in ("physical_qubits", "seconds", "t_gates", "code_distance")}, "assumptions": list(ASSUMPTIONS)}


# ------------------------------------------------------------------ business case
COSTS = {"one_time": ("implementation", "integration", "data_preparation", "training"),
         "per_year": ("licences", "support", "compute", "staff", "error_losses")}


def business_case(incumbent: Mapping[str, float], candidate: Mapping[str, float], *, years: int = 3, discount_rate: float = 0.1, uncertainty: Mapping[str, tuple[float, float]] | None = None) -> dict[str, Any]:
    """Compare a candidate with the solution in use over several years, with every cost item named.

    Both sides need all items of ``COSTS`` plus ``benefit_per_year``; an item that is missing is an error, so nothing is left out
    silently, and a cost that does not arise is entered as 0. Yearly amounts fall due at the end of each year.
    ``uncertainty`` gives, for candidate items, the lowest and highest plausible amount.
    """
    items = [*COSTS["one_time"], *COSTS["per_year"], "benefit_per_year"]
    for who, side in (("incumbent", incumbent), ("candidate", candidate)):
        missing, extra = [k for k in items if k not in side], sorted(set(side) - set(items))
        if missing or extra:
            raise ValidationError(f"{who}: " + "; ".join(x for x in (f"missing {', '.join(missing)} (enter 0 if it does not arise)" if missing else "", f"unknown {', '.join(extra)}" if extra else "") if x))
        if any(isinstance(side[k], bool) or not isinstance(side[k], (int, float)) or not math.isfinite(side[k]) or side[k] < 0 for k in items):
            raise ValidationError(f"{who}: amounts must be finite numbers of at least 0")
    if type(years) is not int or not 1 <= years <= 30 or not math.isfinite(discount_rate) or not 0 <= discount_rate < 1:
        raise ValidationError("years must be 1 to 30 and the discount rate from 0 to below 1")
    ranges = dict(uncertainty or {})
    if set(ranges) - set(items) or any(len(r) != 2 or not 0 <= r[0] <= candidate[k] <= r[1] or not math.isfinite(r[1]) for k, r in ranges.items()):
        raise ValidationError("each uncertainty needs a candidate item and a (low, high) pair around its amount")

    def flows(side):
        year = side["benefit_per_year"] - sum(side[k] for k in COSTS["per_year"])
        return [-sum(side[k] for k in COSTS["one_time"])] + [year] * years

    def advantage(side):
        return sum((a - b) / (1 + discount_rate) ** k for k, (a, b) in enumerate(zip(flows(side), flows(incumbent))))
    base = advantage(candidate)
    better, worse = dict(candidate), dict(candidate)
    drivers = []
    for k, (low, high) in ranges.items():
        good, bad = (high, low) if k == "benefit_per_year" else (low, high)
        better[k], worse[k] = good, bad
        a, b = advantage({**candidate, k: bad}), advantage({**candidate, k: good})
        drivers.append({"item": k, "net_advantage": [a, b], "decides": a < 0 < b})
    drivers.sort(key=lambda d: d["net_advantage"][0] - d["net_advantage"][1])
    difference = [a - b for a, b in zip(flows(candidate), flows(incumbent))]
    total, payback = 0.0, None
    for k, x in enumerate(difference):
        total += x
        if total >= 0:
            payback = float(k) if not k or x <= 0 else k - total / x
            break
    span = [advantage(worse), advantage(better)]
    verdict = "candidate" if span[0] > 0 else "incumbent" if span[1] < 0 else "undecided within the stated uncertainty" if ranges else "candidate" if base > 0 else "incumbent" if base < 0 else "equal"
    cost = lambda side: sum(side[k] for k in COSTS["one_time"]) + years * sum(side[k] for k in COSTS["per_year"])
    return {"net_advantage": base, "net_advantage_range": span, "verdict": verdict, "payback_years": payback, "total_cost": {"incumbent": cost(incumbent), "candidate": cost(candidate)},
            "drivers": drivers, "years": years, "discount_rate": discount_rate, "scope": "arithmetic on the amounts entered; tax, inflation and risk beyond the stated ranges are not included"}


__all__ = ["ASSUMPTIONS", "COSTS", "logical_counts", "shot_budget", "estimate_resources", "business_case"]
