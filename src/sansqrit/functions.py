"""Typed one-line facade over the function registry (API-009).

Each wrapper validates through the same registry path as ``sq.run`` and returns a
:class:`sansqrit.contracts.Result` with an evidence passport.
"""
from __future__ import annotations

from typing import Any, Sequence

from .contracts import Result
from .registry import run


def linear_program(c: Sequence[float], *, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=None, integrality=None,
                   sense: str = "min", names: Sequence[str] | None = None, **options: Any) -> Result:
    """LP/MILP with HiGHS: min or max c.x s.t. A_ub x <= b_ub, A_eq x == b_eq."""
    return run("optimization.linear_program", dict(c=c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
                                                   integrality=integrality, sense=sense, names=names), **options)


def solve_qubo(Q: Any, *, offset: float = 0.0, method: str = "auto", **options: Any) -> Result:
    """Minimise x^T Q x + offset over binary x."""
    return run("optimization.qubo", dict(Q=Q, offset=offset, method=method), **options)


def maxcut(edges: Sequence[tuple], *, n_nodes: int | None = None, p: int = 2, **options: Any) -> Result:
    """Maximum cut of a (weighted) graph; mode='simulator' runs QAOA."""
    return run("optimization.maxcut", dict(edges=edges, n_nodes=n_nodes, p=p), **options)


def knapsack(values: Sequence[float], weights: Any, capacity: Any, *, names: Sequence[str] | None = None, **options: Any) -> Result:
    """0/1 knapsack with one or more capacity constraints."""
    return run("optimization.knapsack", dict(values=values, weights=weights, capacity=capacity, names=names), **options)


def vehicle_routing(*, locations=None, distance_matrix=None, demands=None, vehicles=None, capacity=None,
                    time_windows=None, service_times=None, max_route_distance=None, data=None, **options: Any) -> Result:
    """Capacitated vehicle routing with optional time windows (see sq.describe('logistics.vehicle_routing'))."""
    inputs = {k: v for k, v in dict(locations=locations, distance_matrix=distance_matrix, demands=demands, vehicles=vehicles,
                                    capacity=capacity, time_windows=time_windows, service_times=service_times,
                                    max_route_distance=max_route_distance, data=data).items() if v is not None}
    for k in ("speed", "coordinates", "orders", "fleet", "mapping"):
        if k in options:
            inputs[k] = options.pop(k)
    return run("logistics.vehicle_routing", inputs, **options)


def staff_rostering(staff, days, shifts, demand, *, unavailable=None, preferences=None, forbidden_sequences=None,
                    max_shifts=None, min_shifts=None, fairness_weight: float = 1.0, **options: Any) -> Result:
    """Shift rostering with coverage, availability and rest rules."""
    inputs = dict(staff=staff, days=days, shifts=shifts, demand=demand, unavailable=unavailable, preferences=preferences,
                  max_shifts=max_shifts, min_shifts=min_shifts, fairness_weight=fairness_weight)
    if forbidden_sequences is not None:
        inputs["forbidden_sequences"] = forbidden_sequences
    return run("health.staff_rostering", {k: v for k, v in inputs.items() if v is not None}, **options)


def job_shop(jobs, *, release_times=None, due_dates=None, tardiness_weight: float = 0.0, **options: Any) -> Result:
    """Job-shop scheduling minimising makespan (plus weighted tardiness)."""
    return run("manufacturing.job_shop_scheduling", dict(jobs=jobs, release_times=release_times, due_dates=due_dates,
                                                         tardiness_weight=tardiness_weight), **options)


def portfolio_allocation(*, expected_returns=None, covariance=None, returns=None, risk_aversion: float = 1.0,
                         target_return=None, max_assets=None, min_weight: float = 0.0, max_weight: float = 1.0,
                         min_position=None, budget: float = 1.0, risk_model: str = "variance", assets=None,
                         risk_free_rate: float = 0.0, **options: Any) -> Result:
    """Mean-variance or MAD portfolio with optional cardinality. Not investment advice."""
    return run("finance.portfolio_allocation", dict(expected_returns=expected_returns, covariance=covariance, returns=returns,
                                                    risk_aversion=risk_aversion, target_return=target_return,
                                                    max_assets=max_assets, min_weight=min_weight, max_weight=max_weight,
                                                    min_position=min_position, budget=budget, risk_model=risk_model,
                                                    assets=assets, risk_free_rate=risk_free_rate), **options)


def optimal_power_flow(buses, lines, generators, loads, *, slack_bus=None, base_mva: float = 100.0,
                       allow_load_shedding: bool = False, value_of_lost_load: float = 10000.0, **options: Any) -> Result:
    """DC optimal power flow with LMPs and congestion cost."""
    inputs = dict(buses=buses, lines=lines, generators=generators, loads=loads, base_mva=base_mva,
                  allow_load_shedding=allow_load_shedding, value_of_lost_load=value_of_lost_load)
    if slack_bus is not None:
        inputs["slack_bus"] = slack_bus
    return run("energy.optimal_power_flow", inputs, **options)


__all__ = ["linear_program", "solve_qubo", "maxcut", "knapsack", "vehicle_routing", "staff_rostering", "job_shop",
           "portfolio_allocation", "optimal_power_flow"]
