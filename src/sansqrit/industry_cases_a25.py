"""The generated planning problems used by ``industry_a25.study``.

Every generator draws whole-number data, states the problem with binary variables, and returns the business measures as a
function of the decision. Capacities and requirements are set from a random plan that is known to be possible, so that every
instance has a solution. Baselines with a model of their own (routing, network flow, colouring, convex programs, shortest
paths) are written out here; the others give the same integer program to HiGHS or CP-SAT.
"""
from __future__ import annotations

import heapq
import itertools
import math

import numpy as np
from scipy.optimize import LinearConstraint, linprog, milp, minimize

from .errors import SolverUnavailableError, ValidationError
from .industry_a25 import Expr, Instance, Model, case


def _ints(rng, low, high, *shape):
    return rng.integers(low, high + 1, shape)


def _total(items):
    return sum(items, Expr())


def _one_each(m, x, n, options):
    for i in range(n):
        m.add(_total(x[i, k] for k in range(options)), "==", 1)


def _chosen(x, v):
    """Keys of the binary variables that are 1."""
    return [k for k, e in x.items() if e.value(v) > 0.5]


# ------------------------------------------------------------------ finance
@case("IND-005", "Collateral allocation", "funding_cost", "low", "MILP (HiGHS)")
def collateral(rng):
    assets, exposures = 4, 2
    value, price, plan = _ints(rng, 1, 5, assets, exposures), _ints(rng, 1, 9, assets, exposures), _ints(rng, 0, 2, assets, exposures)
    plan[0] += 1
    stock, need = plan.sum(1), np.maximum(1, (value * plan).sum(0) * 7 // 10)
    m = Model()
    u = {(a, e): m.whole(f"u{a}{e}", min(3, stock[a])) for a in range(assets) for e in range(exposures)}
    for a in range(assets):
        m.add(u[a, 0] + u[a, 1], "<=", stock[a])
    for e in range(exposures):
        m.add(_total(u[a, e] * int(value[a, e]) for a in range(assets)), ">=", need[e])
    cost = _total(u[a, e] * int(price[a, e]) for a, e in u)
    m.cost(cost)
    return Instance({"value": value, "price": price, "stock": stock, "need": need}, m.problem(), lambda v: {"funding_cost": cost.value(v)})


@case("IND-006", "Settlement netting", "unsettled_value", "low", "MILP (HiGHS)")
def settlement(rng):
    n, count = 4, 11
    pairs = [tuple(rng.choice(n, 2, replace=False)) for _ in range(count)]
    amount, cash = _ints(rng, 1, 9, count), _ints(rng, 0, 4, n)
    m = Model()
    x = {k: m.bit(f"x{k}") for k in range(count)}
    for p in range(n):
        m.add(_total(x[k] * int(amount[k] * ((b == p) - (int(a == p)))) for k, (a, b) in enumerate(pairs)), ">=", -int(cash[p]))
    open_value = int(amount.sum()) - _total(x[k] * int(amount[k]) for k in x)
    m.cost(open_value)
    return Instance({"pairs": pairs, "amount": amount, "cash": cash}, m.problem(), lambda v: {"unsettled_value": open_value.value(v)})


# ------------------------------------------------------------------ time-indexed schedules
def _greedy(duration, release, use, capacity, before):
    """Starts of a possible schedule, one task after the other in index order."""
    load, start = {}, []
    for i, d in enumerate(duration):
        t = max([int(release[i]), *(start[a] + int(duration[a]) for a, b in before if b == i)])
        while any(load.get(s, 0) + use[i] > capacity for s in range(t, t + d)):
            t += 1
        for s in range(t, t + d):
            load[s] = load.get(s, 0) + int(use[i])
        start.append(t)
    return start


def _schedule(m, duration, release, use, capacity, before):
    n = len(duration)
    order = _greedy(duration, release, use, capacity, before)
    horizon = max(s + int(d) for s, d in zip(order, duration))
    x = {(i, t): m.bit(f"x{i}.{t}") for i in range(n) for t in range(int(release[i]), horizon - int(duration[i]) + 1)}
    begin = [_total(x[i, t] * t for t in range(horizon) if (i, t) in x) for i in range(n)]
    for i in range(n):
        m.add(_total(x[i, t] for t in range(horizon) if (i, t) in x), "==", 1)
    for s in range(horizon):
        busy = [(i, t) for i, t in x if t <= s < t + duration[i]]
        if sum(use[i] for i in {i for i, _ in busy}) > capacity:
            m.add(_total(x[k] * int(use[k[0]]) for k in busy), "<=", capacity)
    for a, b in before:
        m.add(begin[b] - begin[a], ">=", int(duration[a]))
    return x, begin, horizon


@case("IND-022", "Operating room scheduling", "weighted_delay, utilization", "low", "CP-SAT (OR-Tools)")
def operating_rooms(rng):
    n, rooms = 5, 2
    duration, release, urgency = _ints(rng, 1, 3, n), _ints(rng, 0, 2, n), _ints(rng, 1, 5, n)
    m = Model()
    _, begin, _ = _schedule(m, duration, release, [1] * n, rooms, [])
    delay = _total((begin[i] - int(release[i])) * int(urgency[i]) for i in range(n))
    m.cost(delay)

    def measure(v):
        ends = [begin[i].value(v) + duration[i] for i in range(n)]
        return {"weighted_delay": delay.value(v), "utilization": float(duration.sum() / (rooms * max(ends)))}
    return Instance({"duration": duration, "release": release, "urgency": urgency, "rooms": rooms}, m.problem(), measure)


@case("IND-058", "Maintenance planning", "downtime", "low", "CP-SAT (OR-Tools)")
def maintenance(rng):
    n, crews = 5, 2
    duration = _ints(rng, 1, 2, n)
    m = Model()
    x, _, horizon = _schedule(m, duration, np.zeros(n, int), [1] * n, crews, [])
    traffic = _ints(rng, 1, 9, n, horizon + 1)  # flights lost if the aircraft is away in this slot
    lost = _total(e * int(traffic[i, t:t + duration[i]].sum()) for (i, t), e in x.items())
    m.cost(lost)
    return Instance({"duration": duration, "traffic": traffic, "crews": crews}, m.problem(), lambda v: {"downtime": lost.value(v)})


@case("IND-095", "Project scheduling", "completion_time", "low", "CP-SAT (OR-Tools)")
def project(rng):
    n, capacity = 5, 3
    duration, use = _ints(rng, 1, 3, n), _ints(rng, 1, 2, n)
    before = [(a, b) for a in range(n) for b in range(a + 1, n) if rng.random() < 0.25]
    m = Model()
    _, begin, horizon = _schedule(m, duration, np.zeros(n, int), use, capacity, before)
    end = m.whole("end", horizon)
    for i in range(n):
        if not any(a == i for a, _ in before):
            m.add(end - begin[i], ">=", int(duration[i]))
    m.cost(end)
    return Instance({"duration": duration, "use": use, "capacity": capacity, "before": before}, m.problem(),
                    lambda v: {"completion_time": max(begin[i].value(v) + duration[i] for i in range(n))})


@case("IND-097", "Site logistics", "delay_and_cost, delay_hours, cost", "low", "MILP (HiGHS)")
def site_logistics(rng):
    n, slots, wage = 6, 4, 3
    wanted, load, price = _ints(rng, 0, 2, n), _ints(rng, 1, 3, n), _ints(rng, 1, 6, slots)
    plan = np.array([rng.integers(w, slots) for w in wanted])
    capacity = [max(3, int(load[plan == t].sum())) for t in range(slots)]
    m = Model()
    x = {(i, t): m.bit(f"x{i}.{t}") for i in range(n) for t in range(int(wanted[i]), slots)}
    for i in range(n):
        m.add(_total(x[k] for k in x if k[0] == i), "==", 1)
    for t in range(slots):
        m.add(_total(x[k] * int(load[k[0]]) for k in x if k[1] == t), "<=", capacity[t])
    delay = _total(e * int(t - wanted[i]) for (i, t), e in x.items())
    cost = _total(e * int(price[t] * load[i]) for (i, t), e in x.items())
    m.cost(delay * wage + cost)
    return Instance({"wanted": wanted, "load": load, "price": price, "capacity": capacity}, m.problem(),
                    lambda v: {"delay_and_cost": wage * delay.value(v) + cost.value(v), "delay_hours": delay.value(v), "cost": cost.value(v)})


@case("IND-100", "Post-quantum migration planning", "risk_and_cost, risk, cost", "low", "CP-SAT (OR-Tools)", "annealing")
def migration(rng):
    n, periods = 6, 3
    effort, exposure, price = _ints(rng, 1, 4, n), _ints(rng, 1, 9, n), _ints(rng, 1, 3, periods)
    before = [(a, b) for a in range(n) for b in range(a + 1, n) if rng.random() < 0.15]
    plan = np.sort(_ints(rng, 0, periods - 1, n))
    capacity = [max(3, int(effort[plan == t].sum())) for t in range(periods)]
    m = Model()
    x = {(i, t): m.bit(f"x{i}.{t}") for i in range(n) for t in range(periods)}
    _one_each(m, x, n, periods)
    for t in range(periods):
        m.add(_total(x[i, t] * int(effort[i]) for i in range(n)), "<=", capacity[t])
    when = [x[i, 1] + x[i, 2] * 2 for i in range(n)]
    for a, b in before:
        m.add(when[b] - when[a], ">=", 0)
    risk = _total((when[i] + 1) * int(exposure[i]) for i in range(n))
    cost = _total(x[i, t] * int(effort[i] * price[t]) for i, t in x)
    m.cost(risk + cost)
    return Instance({"effort": effort, "exposure": exposure, "price": price, "capacity": capacity, "before": before}, m.problem(),
                    lambda v: {"risk_and_cost": risk.value(v) + cost.value(v), "risk": risk.value(v), "cost": cost.value(v)})


@case("IND-050", "Assembly sequencing", "cycle_time", "low", "CP-SAT (OR-Tools)")
def assembly(rng):
    n = 5
    duration, setup = _ints(rng, 1, 5, n), _ints(rng, 1, 9, n, n)
    before = [(a, b) for a in range(n) for b in range(a + 1, n) if rng.random() < 0.2]
    m = Model()
    x = {(i, p): m.bit(f"x{i}.{p}") for i in range(n) for p in range(n)}
    _one_each(m, x, n, n)
    for p in range(n):
        m.add(_total(x[i, p] for i in range(n)), "==", 1)
    place = [_total(x[i, p] * p for p in range(n)) for i in range(n)]
    for a, b in before:
        m.add(place[b] - place[a], ">=", 1)
    m.cost(Expr(k=int(duration.sum())))
    for p, i, j in itertools.product(range(n - 1), range(n), range(n)):
        if i != j:
            m.cost_product(x[i, p], x[j, p + 1], int(setup[i, j]))

    def measure(v):
        order = sorted(range(n), key=lambda i: place[i].value(v))
        return {"cycle_time": float(duration.sum() + sum(setup[a, b] for a, b in zip(order, order[1:])))}
    return Instance({"duration": duration, "setup": setup, "before": before}, m.problem(), measure)


@case("IND-091", "Transit timetabling", "waiting_minutes", "low", "CP-SAT (OR-Tools)")
def timetable(rng):
    lines, headway, minutes = 5, 4, 5
    ride, riders, platform = _ints(rng, 0, 3, lines, lines), _ints(rng, 0, 9, lines, lines), _ints(rng, 0, 1, lines)
    m = Model()
    x = {(i, t): m.bit(f"x{i}.{t}") for i in range(lines) for t in range(headway)}
    _one_each(m, x, lines, headway)
    for t in range(headway):
        for s in (0, 1):  # two vehicles at most in a station at a time
            there = [x[i, t] for i in range(lines) if platform[i] == s]
            if len(there) > 2:
                m.add(_total(there), "<=", 2)
    def wait(i, a, j, b):
        return (b - a - ride[i, j]) % headway * minutes * riders[i, j]
    for (i, a), (j, b) in itertools.product(x, x):
        if i != j and wait(i, a, j, b):
            m.cost_product(x[i, a], x[j, b], int(wait(i, a, j, b)))
    people = max(1, int(riders.sum() - np.trace(riders)))
    p = m.problem()
    return Instance({"ride": ride, "riders": riders, "platform": platform}, p, lambda v: {"waiting_minutes": p.objective_value(v) / people})


# ------------------------------------------------------------------ selection and budgets
@case("IND-025", "Clinical trial site allocation", "recruitment_months, setup_cost", "low", "MILP (HiGHS)")
def trial_sites(rng):
    n, patients = 9, 120
    rate, setup, region = _ints(rng, 1, 9, n), _ints(rng, 2, 9, n), np.arange(n) % 3
    plan = np.array([rng.choice(np.flatnonzero(region == r)) for r in range(3)])
    budget = int(max(setup[plan].sum(), setup.sum() // 2))
    m = Model("max")
    x = {i: m.bit(f"x{i}") for i in range(n)}
    m.add(_total(x[i] * int(setup[i]) for i in x), "<=", budget)
    for r in range(3):
        m.add(_total(x[i] for i in x if region[i] == r), ">=", 1)
    speed, cost = _total(x[i] * int(rate[i]) for i in x), _total(x[i] * int(setup[i]) for i in x)
    m.cost(speed)
    return Instance({"rate": rate, "setup": setup, "region": region, "budget": budget, "patients": patients}, m.problem(),
                    lambda v: {"recruitment_months": patients / max(speed.value(v), 1e-9), "setup_cost": cost.value(v)})


@case("IND-071", "Assortment optimization", "margin", "high", "MILP (HiGHS)")
def assortment(rng):
    n = 12
    margin, space = _ints(rng, 3, 12, n), _ints(rng, 1, 3, n)
    overlap = {(a, b): int(rng.integers(1, 5)) for a, b in itertools.combinations(range(n), 2) if rng.random() < 0.25}
    m = Model("max")
    x = {i: m.bit(f"x{i}") for i in range(n)}
    m.add(_total(x[i] * int(space[i]) for i in x), "<=", int(space.sum() // 2))
    m.cost(_total(x[i] * int(margin[i]) for i in x))
    for (a, b), w in overlap.items():  # sales that one product takes from the other
        m.cost_product(x[a], x[b], -w)
    p = m.problem()
    return Instance({"margin": margin, "space": space, "overlap": overlap}, p, lambda v: {"margin": p.objective_value(v)})


@case("IND-072", "Promotion planning", "incremental_margin, campaign_cost", "high", "MILP (HiGHS)")
def promotion(rng):
    groups, options = 6, 3
    cost = np.cumsum(_ints(rng, 1, 3, groups, options), axis=1)
    gain = np.cumsum(_ints(rng, 1, 6, groups, options), axis=1)
    m = Model("max")
    x = {(g, k): m.bit(f"x{g}.{k}") for g in range(groups) for k in range(options)}
    for g in range(groups):
        m.add(_total(x[g, k] for k in range(options)), "<=", 1)
    spend = _total(e * int(cost[k]) for k, e in x.items())
    m.add(spend, "<=", int(cost[:, 1].sum() // 2))
    won = _total(e * int(gain[k]) for k, e in x.items())
    m.cost(won)
    return Instance({"cost": cost, "gain": gain}, m.problem(), lambda v: {"incremental_margin": won.value(v), "campaign_cost": spend.value(v)})


@case("IND-074", "Shelf allocation", "profit, shelf_used", "high", "MILP (HiGHS)")
def shelf(rng):
    n, facings = 6, 3
    width, must = _ints(rng, 1, 3, n), rng.random(n) < 0.3
    gain = -np.sort(-_ints(rng, 1, 9, n, facings), axis=1)  # each further facing sells less
    length = int(max(width[must].sum(), width.sum() * 3 // 2))
    m = Model("max")
    x = {(i, k): m.bit(f"x{i}.{k}") for i in range(n) for k in range(facings)}
    used = _total(e * int(width[i]) for (i, _), e in x.items())
    m.add(used, "<=", length)
    for i in np.flatnonzero(must):
        m.add(_total(x[i, k] for k in range(facings)), ">=", 1)
    m.cost(_total(e * int(gain[k]) for k, e in x.items()))

    def measure(v):  # facings of a product are alike, so their number decides
        shown = [round(sum(x[i, k].value(v) for k in range(facings))) for i in range(n)]
        return {"profit": float(sum(gain[i, :c].sum() for i, c in enumerate(shown))), "shelf_used": used.value(v) / length}
    return Instance({"width": width, "gain": gain, "must": must, "length": length}, m.problem(), measure)


@case("IND-106", "Emissions abatement portfolio", "cost_per_tonne, abated", "low", "MILP (HiGHS)")
def abatement(rng):
    n = 10
    tonnes, cost = _ints(rng, 2, 9, n), _ints(rng, 1, 12, n)
    exclusive = [(a, a + 1) for a in range(0, n - 1, 2) if rng.random() < 0.6]
    target = int(sum(min(tonnes[a], tonnes[a + 1]) for a in range(0, n - 1, 2)))
    m = Model()
    x = {i: m.bit(f"x{i}") for i in range(n)}
    done, paid = _total(x[i] * int(tonnes[i]) for i in x), _total(x[i] * int(cost[i]) for i in x)
    m.add(done, ">=", target)
    for a, b in exclusive:
        m.add(x[a] + x[b], "<=", 1)
    m.cost(paid)  # cost of the required reduction; reductions beyond the target are not credited
    return Instance({"tonnes": tonnes, "cost": cost, "exclusive": exclusive, "target": target}, m.problem(),
                    lambda v: {"cost_per_tonne": paid.value(v) / target, "abated": done.value(v)})


@case("IND-054", "Aircraft cargo loading", "payload, imbalance", "high", "MILP (HiGHS)")
def cargo(rng):
    n = 7
    value, mass = _ints(rng, 2, 9, n), _ints(rng, 1, 5, n)
    limit, tilt = int(mass.sum() * 2 // 3), 3
    m = Model("max")
    x = {(i, s): m.bit(f"x{i}.{s}") for i in range(n) for s in (0, 1)}
    for i in range(n):
        m.add(x[i, 0] + x[i, 1], "<=", 1)
    m.add(_total(e * int(mass[i]) for (i, _), e in x.items()), "<=", limit)
    moment = _total(e * int(mass[i] * (1 if s else -1)) for (i, s), e in x.items())
    m.add(moment, "<=", tilt)
    m.add(moment, ">=", -tilt)
    payload = _total(e * int(value[i]) for (i, _), e in x.items())
    m.cost(payload)
    return Instance({"value": value, "mass": mass, "limit": limit, "tilt": tilt}, m.problem(),
                    lambda v: {"payload": payload.value(v), "imbalance": abs(moment.value(v))})


# ------------------------------------------------------------------ coverage
def _coverage(rng, m, areas, sites, reach):
    """Areas near a site are covered by it. Returns the site bits and the covered-area bits."""
    here, there = rng.random((areas, 2)), rng.random((sites, 2))
    near = np.linalg.norm(here[:, None] - there[None], axis=2) < reach
    for a in np.flatnonzero(~near.any(1)):
        near[a, rng.integers(sites)] = True
    x = {j: m.bit(f"site{j}") for j in range(sites)}
    y = {a: m.bit(f"area{a}") for a in range(areas)}
    for a in range(areas):
        m.add(y[a] - _total(x[j] for j in np.flatnonzero(near[a]).tolist()), "<=", 0)
    return near, there, x, y


def _covered(near, x, v, weight):
    on = [j for j in x if x[j].value(v) > 0.5]
    return float(weight[near[:, on].any(1)].sum()) if on else 0.0


def _coverage_case(rng, *, budget_share=None, most=None, reach=0.4, charge=0, apart=0.0):
    areas, sites = 7, 7
    people, price = _ints(rng, 1, 9, areas), _ints(rng, 1, 5, sites)
    m = Model("max")
    near, place, x, y = _coverage(rng, m, areas, sites, reach)
    spent = _total(x[j] * int(price[j]) for j in x)
    if budget_share:
        m.add(spent, "<=", max(int(price.max()), int(price.sum() * budget_share)))
    if most:
        m.add(_total(x.values()), "<=", most)
    for a, b in itertools.combinations(range(sites), 2):
        if np.linalg.norm(place[a] - place[b]) < apart:
            m.add(x[a] + x[b], "<=", 1)
    m.cost(_total(y[a] * int(people[a]) for a in y) - spent * charge)
    return Instance({"people": people, "price": price, "near": near}, m.problem(), lambda v: {}), near, x, people, spent


@case("IND-078", "Cell placement", "people_covered, covered_per_cost", "high", "MILP (HiGHS)")
def cells(rng):
    i, near, x, people, spent = _coverage_case(rng, budget_share=0.35)
    i.measure = lambda v: {"people_covered": _covered(near, x, v, people), "covered_per_cost": _covered(near, x, v, people) / max(1.0, spent.value(v))}
    return i


@case("IND-092", "Emergency resource placement", "response_coverage, stations", "high", "MILP (HiGHS)")
def emergency(rng):
    i, near, x, people, _ = _coverage_case(rng, most=2, reach=0.35)
    i.measure = lambda v: {"response_coverage": _covered(near, x, v, people) / float(people.sum()), "stations": float(len(_chosen(x, v)))}
    return i


@case("IND-098", "Facility allocation", "coverage_less_cost, people_covered, cost", "high", "MILP (HiGHS)")
def facilities(rng):
    i, near, x, people, spent = _coverage_case(rng, budget_share=0.6, charge=1)
    i.measure = lambda v: {"coverage_less_cost": _covered(near, x, v, people) - spent.value(v), "people_covered": _covered(near, x, v, people), "cost": spent.value(v)}
    return i


@case("IND-105", "Environmental sensor placement", "area_covered, sensors", "high", "MILP (HiGHS)")
def sensors(rng):
    i, near, x, area, _ = _coverage_case(rng, most=3, reach=0.3, apart=0.25)
    i.measure = lambda v: {"area_covered": _covered(near, x, v, area) / float(area.sum()), "sensors": float(len(_chosen(x, v)))}
    return i


# ------------------------------------------------------------------ assignment and networks
def _network(rng, customers, hubs, unit):
    """Each customer goes to one open hub. Hub sizes come from a random plan."""
    amount, ship, fixed = _ints(rng, 1, 4, customers), _ints(rng, 1, 6, customers, hubs), _ints(rng, 5, 15, hubs)
    plan = _ints(rng, 0, hubs - 1, customers)
    size = [max(5, int(amount[plan == h].sum())) for h in range(hubs)]
    m = Model()
    x = {(c, h): m.bit(f"x{c}.{h}") for c in range(customers) for h in range(hubs)}
    y = {h: m.bit(f"open{h}") for h in range(hubs)}
    _one_each(m, x, customers, hubs)
    for h in range(hubs):
        m.add(_total(x[c, h] * int(amount[c]) for c in range(customers)) - y[h] * size[h], "<=", 0)
    move, opened = _total(e * int(amount[c] * ship[c, h] * unit) for (c, h), e in x.items()), _total(y[h] * int(fixed[h]) for h in y)
    m.cost(move + opened)
    return {"amount": amount, "ship": ship, "fixed": fixed, "size": size}, m, move, opened


@case("IND-044", "Carbon capture network", "cost_per_tonne", "low", "MILP (HiGHS)")
def carbon_network(rng):
    data, m, move, opened = _network(rng, 5, 3, 1)
    tonnes = float(data["amount"].sum())
    return Instance(data, m.problem(), lambda v: {"cost_per_tonne": (move.value(v) + opened.value(v)) / tonnes})


@case("IND-068", "Network design", "landed_cost, facility_cost", "low", "MILP (HiGHS)")
def network_design(rng):
    data, m, move, opened = _network(rng, 6, 3, 1)
    return Instance(data, m.problem(), lambda v: {"landed_cost": move.value(v) + opened.value(v), "facility_cost": opened.value(v)})


@case("IND-062", "Robot task assignment", "cycle_time", "low", "MILP (HiGHS)")
def robots(rng):
    tasks, count = 7, 3
    seconds, able = _ints(rng, 1, 6, tasks, count), rng.random((tasks, count)) < 0.8
    able[np.arange(tasks), _ints(rng, 0, count - 1, tasks)] = True
    first = [int(np.flatnonzero(able[t])[0]) for t in range(tasks)]
    top = max(sum(int(seconds[t, r]) for t in range(tasks) if first[t] == r) for r in range(count))
    m = Model()
    x = {(t, r): m.bit(f"x{t}.{r}") for t in range(tasks) for r in range(count) if able[t, r]}
    for t in range(tasks):
        m.add(_total(e for (a, _), e in x.items() if a == t), "==", 1)
    load = [_total(e * int(seconds[t, r]) for (t, r), e in x.items() if r == k) for k in range(count)]
    end = m.whole("end", top)
    for w in load:
        m.add(w - end, "<=", 0)
    m.cost(end)
    return Instance({"seconds": seconds, "able": able}, m.problem(), lambda v: {"cycle_time": max(w.value(v) for w in load)})


@case("IND-075", "Fulfillment assignment", "cost_with_penalties, shipping_cost, on_time_share", "low", "min-cost flow (network LP)")
def fulfillment(rng):
    orders, nodes, fine = 7, 3, 5
    ship, days, promise = _ints(rng, 1, 9, orders, nodes), _ints(rng, 1, 5, orders, nodes), _ints(rng, 2, 4, orders)
    room = np.maximum(2, np.bincount(_ints(rng, 0, nodes - 1, orders), minlength=nodes))
    late = days > promise[:, None]
    price = ship + fine * late
    m = Model()
    x = {(o, n): m.bit(f"x{o}.{n}") for o in range(orders) for n in range(nodes)}
    _one_each(m, x, orders, nodes)
    for n in range(nodes):
        m.add(_total(x[o, n] for o in range(orders)), "<=", int(room[n]))
    m.cost(_total(e * int(price[k]) for k, e in x.items()))

    def measure(v):
        on = _chosen(x, v)
        return {"cost_with_penalties": float(sum(price[k] for k in on)), "shipping_cost": float(sum(ship[k] for k in on)), "on_time_share": 1 - sum(bool(late[k]) for k in on) / orders}

    def flow():
        """Orders are sources of one unit, nodes sinks with a capacity. The matrix is totally unimodular, so the flow is whole."""
        rows = np.kron(np.eye(orders), np.ones(nodes)), np.kron(np.ones(orders), np.eye(nodes))
        r = linprog(price.ravel(), A_eq=rows[0], b_eq=np.ones(orders), A_ub=rows[1], b_ub=room, bounds=(0, 1), method="highs-ds")
        f = r.x.round()
        if np.abs(f - r.x).max() > 1e-6:
            raise ValidationError("the network flow is not whole")
        return measure({f"x{o}.{n}": f[o * nodes + n] for o, n in x}), 0
    return Instance({"ship": ship, "days": days, "promise": promise, "room": room}, m.problem(), measure, flow)


@case("IND-107", "Cloud workload placement", "cost_with_penalties, host_cost, sla_breaches", "low", "CP-SAT (OR-Tools)")
def workloads(rng):
    jobs, hosts, fine = 6, 3, 4
    cores, slow = _ints(rng, 1, 4, jobs), rng.random((jobs, hosts)) < 0.35
    plan, price = _ints(rng, 0, hosts - 1, jobs), _ints(rng, 4, 12, hosts)
    size = [max(5, int(cores[plan == h].sum())) for h in range(hosts)]
    apart = [(a, b) for a, b in itertools.combinations(range(jobs), 2) if plan[a] != plan[b] and rng.random() < 0.2]
    m = Model()
    x = {(j, h): m.bit(f"x{j}.{h}") for j in range(jobs) for h in range(hosts)}
    y = {h: m.bit(f"on{h}") for h in range(hosts)}
    _one_each(m, x, jobs, hosts)
    for h in range(hosts):
        m.add(_total(x[j, h] * int(cores[j]) for j in range(jobs)) - y[h] * size[h], "<=", 0)
        for a, b in apart:
            m.add(x[a, h] + x[b, h], "<=", 1)
    rent, breaches = _total(y[h] * int(price[h]) for h in y), _total(e for k, e in x.items() if slow[k])
    m.cost(rent + breaches * fine)
    return Instance({"cores": cores, "slow": slow, "price": price, "size": size, "apart": apart}, m.problem(),
                    lambda v: {"cost_with_penalties": rent.value(v) + fine * breaches.value(v), "host_cost": rent.value(v), "sla_breaches": breaches.value(v)})


@case("IND-066", "Container stowage", "handling_score, rehandles, heavy_on_light", "low", "MILP (HiGHS)")
def stowage(rng):
    boxes, stacks = 6, 3
    port, weight = _ints(rng, 1, 4, boxes), _ints(rng, 1, 5, boxes)
    plan = rng.permutation(boxes).reshape(stacks, 2)  # a possible plan; the strongest stack carries no more than this
    heaviest = int(weight[plan].sum(1).max())
    m = Model()
    x = {(c, s, t): m.bit(f"x{c}.{s}.{t}") for c in range(boxes) for s in range(stacks) for t in (0, 1)}
    full = {(s, t): _total(x[c, s, t] for c in range(boxes)) for s in range(stacks) for t in (0, 1)}
    for c in range(boxes):
        m.add(_total(x[c, s, t] for s in range(stacks) for t in (0, 1)), "==", 1)
    for s in range(stacks):
        m.add(full[s, 0], "<=", 1)
        m.add(full[s, 1] - full[s, 0], "<=", 0)  # nothing hangs in the air
        m.add(_total(x[c, s, t] * int(weight[c]) for c in range(boxes) for t in (0, 1)), "<=", heaviest)
    pairs = [(a, b) for a in range(boxes) for b in range(boxes) if a != b]  # a stands on b
    blocked, unstable = {k for k in pairs if port[k[1]] < port[k[0]]}, {k for k in pairs if weight[k[0]] > weight[k[1]]}
    for (a, b), s in itertools.product(pairs, range(stacks)):
        w = 5 * ((a, b) in blocked) + ((a, b) in unstable)
        if w:
            m.cost_product(x[a, s, 1], x[b, s, 0], w)

    def measure(v):
        on = _chosen(x, v)
        stand = [(a, b) for a, s, t in on if t for b, r, u in on if r == s and not u]
        r, h = sum(k in blocked for k in stand), sum(k in unstable for k in stand)
        return {"handling_score": float(5 * r + h), "rehandles": float(r), "heavy_on_light": float(h)}
    return Instance({"port": port, "weight": weight, "heaviest": heaviest}, m.problem(), measure)


@case("IND-076", "Spectrum assignment", "net_throughput, interference, throughput", "high", "graph coloring (DSATUR with local search)")
def spectrum(rng):
    n, channels = 8, 3
    edges = {(a, b): int(rng.integers(2, 10)) for a, b in itertools.combinations(range(n), 2) if rng.random() < 0.45}
    rate = _ints(rng, 4, 9, n, channels)
    m = Model("max")
    x = {(i, c): m.bit(f"x{i}.{c}") for i in range(n) for c in range(channels)}
    _one_each(m, x, n, channels)
    m.cost(_total(e * int(rate[k]) for k, e in x.items()))
    for ((a, b), w), c in itertools.product(edges.items(), range(channels)):
        m.cost_product(x[a, c], x[b, c], -w)

    def score(colour):
        noise, got = sum(w for (a, b), w in edges.items() if colour[a] == colour[b]), sum(rate[i, c] for i, c in enumerate(colour))
        return {"net_throughput": float(got - noise), "interference": float(noise), "throughput": float(got)}

    def colouring():
        """DSATUR: the vertex whose neighbours use the most channels comes first. Then single and paired changes while they help."""
        near = {i: {} for i in range(n)}
        for (a, b), w in edges.items():
            near[a][b] = near[b][a] = w
        colour = {}
        while len(colour) < n:
            i = max((i for i in range(n) if i not in colour), key=lambda i: (len({colour[j] for j in near[i] if j in colour}), sum(near[i].values()), -i))
            colour[i] = max(range(channels), key=lambda c: rate[i, c] - sum(w for j, w in near[i].items() if colour.get(j) == c))
        best = [colour[i] for i in range(n)]
        while True:
            moves = [[*best[:i], c, *best[i + 1:]] for i in range(n) for c in range(channels)]
            moves += [[*best[:i], best[j], *best[i + 1:j], best[i], *best[j + 1:]] for i, j in itertools.combinations(range(n), 2)]
            top = max(moves, key=lambda k: score(k)["net_throughput"])
            if score(top)["net_throughput"] <= score(best)["net_throughput"]:
                return score(best), 0
            best = top
    return Instance({"edges": edges, "rate": rate}, m.problem(), lambda v: score([max(range(channels), key=lambda c: x[i, c].value(v)) for i in range(n)]), colouring)


# ------------------------------------------------------------------ energy
@case("IND-035", "Mine production scheduling", "npv, tonnes", "high", "MILP (HiGHS)")
def mine(rng):
    blocks, periods = 7, 3
    profit, tonnes = _ints(rng, -4, 12, blocks), _ints(rng, 1, 4, blocks)
    above = {b: int(rng.integers(0, b)) for b in range(2, blocks) if rng.random() < 0.7}
    capacity = max(4, int(tonnes.sum() // 3))
    m = Model("max")
    x = {(b, t): m.bit(f"x{b}.{t}") for b in range(blocks) for t in range(periods)}
    for b in range(blocks):
        m.add(_total(x[b, t] for t in range(periods)), "<=", 1)
    for t in range(periods):
        m.add(_total(x[b, t] * int(tonnes[b]) for b in range(blocks)), "<=", capacity)
        for b, a in above.items():
            m.add(_total(x[b, s] - x[a, s] for s in range(t + 1)), "<=", 0)
    npv, dug = _total(e * float(profit[b] * 0.9 ** t) for (b, t), e in x.items()), _total(e * int(tonnes[b]) for (b, _), e in x.items())
    m.cost(npv)
    return Instance({"profit": profit, "tonnes": tonnes, "above": above, "capacity": capacity}, m.problem(), lambda v: {"npv": npv.value(v), "tonnes": dug.value(v)})


@case("IND-037", "Unit commitment", "cost, smallest_reserve", "low", "MILP (HiGHS)")
def units(rng):
    count, periods = 3, 3
    low, extra = _ints(rng, 1, 3, count), _ints(rng, 1, 4, count)
    idle, fuel, start = _ints(rng, 1, 5, count), _ints(rng, 1, 4, count), _ints(rng, 1, 9, count)
    size = low + extra
    demand = np.array([int(rng.integers(low.min(), size.sum() * 3 // 4 + 1)) for _ in range(periods)])
    m = Model()
    on = {(u, t): m.bit(f"on{u}.{t}") for u in range(count) for t in range(periods)}
    high = {(u, t): m.bit(f"high{u}.{t}") for u in range(count) for t in range(periods)}
    ready = {}
    for t in range(periods):
        m.add(_total(on[u, t] * int(low[u]) + high[u, t] * int(extra[u]) for u in range(count)), ">=", int(demand[t]))
        ready[t] = _total(on[u, t] * int(size[u]) for u in range(count))
        m.add(ready[t], ">=", min(int(size.sum()), int(demand[t]) + 1))
        for u in range(count):
            m.add(high[u, t] - on[u, t], "<=", 0)
            m.cost(on[u, t] * int(idle[u] + fuel[u] * low[u]) + high[u, t] * int(fuel[u] * extra[u]))
            m.cost_product(on[u, t], 1 - on[u, t - 1] if t else Expr(k=1), int(start[u]))
    p = m.problem()
    return Instance({"low": low, "extra": extra, "idle": idle, "fuel": fuel, "start": start, "demand": demand}, p,
                    lambda v: {"cost": p.objective_value(v), "smallest_reserve": min(ready[t].value(v) - float(demand[t]) for t in ready)})


@case("IND-040", "Storage dispatch", "operating_cost, energy_shifted", "low", "MILP (HiGHS)")
def storage(rng):
    slots, room, loss = 8, 3, 1.15
    price, load = _ints(rng, 1, 12, slots), _ints(rng, 1, 4, slots)
    m = Model()
    fill, draw = {t: m.bit(f"fill{t}") for t in range(slots)}, {t: m.bit(f"draw{t}") for t in range(slots)}
    level = Expr()
    for t in range(slots):
        level = level + fill[t] - draw[t]
        m.add(level, ">=", 0)
        if t < slots - 1:
            m.add(level, "<=", room)
    m.add(level, "==", 0)
    bill = _total((fill[t] * loss - draw[t] + int(load[t])) * int(price[t]) for t in range(slots))
    m.cost(bill)
    moved = _total(draw.values())
    return Instance({"price": price, "load": load, "room": room, "loss": loss}, m.problem(), lambda v: {"operating_cost": bill.value(v), "energy_shifted": moved.value(v)})


@case("IND-041", "Grid restoration", "restoration_hours", "low", "graph optimization (shortest path over repaired sets)")
def restoration(rng):
    lines = 5  # line k feeds node k+1 from node parent[k]; every line is damaged and one crew repairs them
    parent, hours, people = [int(rng.integers(0, k + 1)) for k in range(lines)], _ints(rng, 1, 4, lines), _ints(rng, 1, 9, lines)
    needs = {k: parent[k] - 1 for k in range(lines) if parent[k]}
    m = Model()
    x = {(k, p): m.bit(f"x{k}.{p}") for k in range(lines) for p in range(lines)}
    _one_each(m, x, lines, lines)
    for p in range(lines):
        m.add(_total(x[k, p] for k in range(lines)), "==", 1)
    place = [_total(x[k, p] * p for p in range(lines)) for k in range(lines)]
    for k, a in needs.items():
        m.add(place[k] - place[a], ">=", 1)
    everyone = float(people.sum())
    for (k, p), (j, q) in itertools.product(x, x):
        if q <= p and (j != k) == (q != p):
            m.cost_product(x[k, p], x[j, q], int(people[k] * hours[j]))

    def average(order):
        clock, total = 0, 0.0
        for k in order:
            clock += int(hours[k])
            total += clock * int(people[k])
        return {"restoration_hours": total / everyone}

    def shortest_path():
        """Dijkstra from 'nothing repaired' to 'everything repaired'. Each hour costs the number of people still without power."""
        queue, seen, end = [(0, 0, ())], set(), (1 << lines) - 1
        while queue:
            cost, done, order = heapq.heappop(queue)
            if done == end:
                return average(order), 0
            if done in seen:
                continue
            seen.add(done)
            dark = sum(int(people[k]) for k in range(lines) if not done >> k & 1)
            for k in range(lines):
                if not done >> k & 1 and (k not in needs or done >> needs[k] & 1):
                    heapq.heappush(queue, (cost + dark * int(hours[k]), done | 1 << k, (*order, k)))
        raise ValidationError("the network cannot be restored")
    return Instance({"parent": parent, "hours": hours, "people": people}, m.problem(), lambda v: average(sorted(range(lines), key=lambda k: place[k].value(v))), shortest_path)


@case("IND-052", "Charging coordination", "peak_load", "low", "MILP (HiGHS)")
def charging(rng):
    cars, slots = 6, 5
    base, arrive = _ints(rng, 0, 4, slots), _ints(rng, 0, 2, cars)
    need = np.array([int(rng.integers(1, slots - a + 1)) for a in arrive])
    m = Model()
    x = {(c, t): m.bit(f"x{c}.{t}") for c in range(cars) for t in range(int(arrive[c]), slots)}
    for c in range(cars):
        m.add(_total(e for (a, _), e in x.items() if a == c), "==", int(need[c]))
    load = [_total(e for (_, s), e in x.items() if s == t) + int(base[t]) for t in range(slots)]
    peak = m.whole("peak", int(base.max()) + cars)
    for w in load:
        m.add(w - peak, "<=", 0)
    m.cost(peak)
    return Instance({"base": base, "arrive": arrive, "need": need}, m.problem(), lambda v: {"peak_load": max(w.value(v) for w in load)})


@case("IND-061", "Production lot sizing", "total_cost", "low", "MILP (HiGHS)")
def lots(rng):
    periods, size = 5, 3
    demand, setup, hold = _ints(rng, 0, size, periods), _ints(rng, 3, 12, periods), _ints(rng, 1, 2, periods)
    m = Model()
    lot = [m.whole(f"lot{t}", size) for t in range(periods)]
    run = [m.bit(f"run{t}") for t in range(periods)]
    stock = Expr()
    for t in range(periods):
        stock = stock + lot[t] - int(demand[t])
        m.add(stock, ">=", 0)
        m.add(lot[t] - run[t] * size, "<=", 0)
        m.cost(run[t] * int(setup[t]) + stock * int(hold[t]))
    p = m.problem()
    return Instance({"demand": demand, "setup": setup, "hold": hold}, p, lambda v: {"total_cost": p.objective_value(v)})


# ------------------------------------------------------------------ blends
def _blend(rng, m, parts, top, total):
    """Whole units of each part; the quality limits are met by a random mix."""
    quality = _ints(rng, -5, 5, parts, 2)
    plan = np.bincount(_ints(rng, 0, parts - 1, total), minlength=parts)
    plan = np.minimum(plan, top)
    quality -= np.maximum(0, np.ceil((quality * plan[:, None]).sum(0) / max(1, plan.sum())).astype(int))
    return quality, plan, [m.whole(f"part{j}", top) for j in range(parts)]


@case("IND-048", "Refinery blending", "margin, sulfur_reserve", "high", "LP (HiGHS, continuous amounts)")
def refinery(rng):
    parts, top = 5, 3
    m = Model("max")
    quality, plan, amount = _blend(rng, m, parts, top, 7)
    profit, total = _ints(rng, 1, 9, parts), int(plan.sum())
    m.add(_total(amount), "==", total)
    for q in range(2):  # distance from the octane and the sulfur limit; the sum over the blend may not be positive
        m.add(_total(amount[j] * int(quality[j, q]) for j in range(parts)), "<=", 0)
    m.cost(_total(amount[j] * int(profit[j]) for j in range(parts)))

    def measure(units):
        return {"margin": float(profit @ units), "sulfur_reserve": float(-(quality[:, 1] @ units))}

    def lp():
        r = linprog(-profit, A_ub=quality.T, b_ub=[0, 0], A_eq=np.ones((1, parts)), b_eq=[total], bounds=(0, top), method="highs")
        return measure(r.x), int((quality.T @ r.x > 1e-6).sum())
    return Instance({"quality": quality, "profit": profit, "total": total, "top": top}, m.problem(), lambda v: measure(np.array([a.value(v) for a in amount])), lp)


@case("IND-089", "Food formulation", "cost, protein", "low", "LP (HiGHS, continuous amounts)")
def food(rng):
    foods, top = 6, 3
    content, price, plan = _ints(rng, 0, 5, foods, 3), _ints(rng, 1, 9, foods), _ints(rng, 0, 2, foods)
    need = (content * plan[:, None]).sum(0)
    m = Model()
    amount = [m.whole(f"food{j}", top) for j in range(foods)]
    for k in range(3):
        m.add(_total(amount[j] * int(content[j, k]) for j in range(foods)), ">=", int(need[k]))
    m.cost(_total(amount[j] * int(price[j]) for j in range(foods)))

    def measure(units):
        return {"cost": float(price @ units), "protein": float(content[:, 0] @ units)}

    def lp():
        r = linprog(price, A_ub=-content.T, b_ub=-need, bounds=(0, top), method="highs")
        return measure(r.x), int((content.T @ r.x < need - 1e-6).sum())
    return Instance({"content": content, "price": price, "need": need, "top": top}, m.problem(), lambda v: measure(np.array([a.value(v) for a in amount])), lp)


@case("IND-086", "Crop planning", "yield_value, water_used", "high", "MILP (HiGHS)")
def crops(rng):
    fields, kinds = 6, 3
    harvest, water = _ints(rng, 2, 9, fields, kinds), _ints(rng, 1, 4, kinds)
    supply, most = int(fields * water.mean() * 0.7) + 1, 3
    m = Model("max")
    x = {(f, k): m.bit(f"x{f}.{k}") for f in range(fields) for k in range(kinds)}
    for f in range(fields):
        m.add(_total(x[f, k] for k in range(kinds)), "<=", 1)
    for k in range(kinds):
        m.add(_total(x[f, k] for f in range(fields)), "<=", most)
    used, got = _total(e * int(water[k]) for (_, k), e in x.items()), _total(e * int(harvest[k]) for k, e in x.items())
    m.add(used, "<=", supply)
    m.cost(got)
    return Instance({"harvest": harvest, "water": water, "supply": supply}, m.problem(), lambda v: {"yield_value": got.value(v), "water_used": used.value(v)})


# ------------------------------------------------------------------ hybrid methods: whole decisions by annealing, amounts by a convex program
@case("IND-090", "Irrigation scheduling", "yield_less_cost, water_used", "high", "MILP (HiGHS, continuous amounts)", "hybrid")
def irrigation(rng):
    fields, days, top = 3, 3, 2
    supply, valve = _ints(rng, 2, 4, days), _ints(rng, 1, 2, fields)
    worth = -np.sort(-_ints(rng, 1, 7, fields, 4), axis=1)  # value of the 1st to 4th unit of water in a field
    n = fields * days

    def program(open_valves=None):
        """Variables: water per field and day, valve per field and day, water per value step of a field."""
        c = np.r_[np.zeros(n), np.repeat(valve, days), -worth.ravel()].astype(float)
        rows, upper = [], []
        for d in range(days):
            r = np.zeros(len(c)); r[d:n:days] = 1
            rows.append(r); upper.append(supply[d])
        for k in range(n):
            r = np.zeros(len(c)); r[k], r[n + k] = 1, -top
            rows.append(r); upper.append(0)
        for f in range(fields):
            r = np.zeros(len(c)); r[2 * n + 4 * f:2 * n + 4 * f + 4] = 1; r[f * days:(f + 1) * days] = -1
            rows.append(r); upper.append(0)
        high = np.r_[np.full(n, top), np.ones(n), np.ones(4 * fields)]
        if open_valves is not None:
            high[n:2 * n] = open_valves
        r = milp(c, constraints=LinearConstraint(np.array(rows), -np.inf, upper), bounds=(np.zeros(len(c)), high), integrality=np.r_[np.zeros(n), np.ones(n), np.zeros(4 * fields)])
        return {"yield_less_cost": float(-r.fun), "water_used": float(r.x[:n].sum())}

    m = Model("max")
    water = {(f, d): m.whole(f"water{f}.{d}", top) for f in range(fields) for d in range(days)}
    steps = {f: [m.bit(f"step{f}.{k}") for k in range(4)] for f in range(fields)}
    for d in range(days):
        m.add(_total(water[f, d] for f in range(fields)), "<=", int(supply[d]))
    for f in range(fields):
        m.add(_total(steps[f]) - _total(water[f, d] for d in range(days)), "<=", 0)
        m.cost(_total(s * int(worth[f, k]) for k, s in enumerate(steps[f])))
        for d in range(days):  # the valve is open if either digit of the amount is 1
            a, b = (Expr({v: 1}) for v in water[f, d].c)
            m.cost((a + b) * -int(valve[f]))
            m.cost_product(a, b, int(valve[f]))
    p = m.problem()

    def measure(v):
        return {"yield_less_cost": p.objective_value(v), "water_used": sum(w.value(v) for w in water.values())}
    return Instance({"supply": supply, "valve": valve, "worth": worth, "top": top}, p, measure, lambda: (program(), 0),
                    lambda v: program(np.array([float(water[f, d].value(v) > 0.5) for f in range(fields) for d in range(days)])))


def _cheapest_split(linear, square, gain, high, need):
    """Minimise sum(linear f + square f^2) with sum(gain f) >= need and 0 <= f <= high, through its one multiplier."""
    if gain @ high < need - 1e-9:
        return None
    flow = lambda k: np.clip((k * gain - linear) / (2 * square), 0, high)
    a, b = 0.0, float(np.max((linear + 2 * square * high) / gain)) + 1
    for _ in range(100):
        k = (a + b) / 2
        a, b = (a, k) if gain @ flow(k) >= need else (k, b)
    return flow(b)


@case("IND-031", "Process flowsheet optimization", "energy, product_yield", "low", "MINLP (all unit choices, convex program for each)", "hybrid")
def flowsheet(rng):
    count, levels = 5, 3
    linear, square, fixed = _ints(rng, 1, 4, count) / 1.0, _ints(rng, 1, 4, count) / 4.0, _ints(rng, 2, 9, count) / 1.0
    gain, size = _ints(rng, 2, 5, count), _ints(rng, 1, 3, count)  # product per level; feed per level
    need = int((gain * levels).sum() * rng.uniform(0.3, 0.6))
    per_feed = gain / size

    def energy(flow, on):
        return float((linear * flow + square * flow ** 2 + fixed * on).sum())

    def solve(on):
        used = np.flatnonzero(on)
        if not len(used):
            return None
        f = _cheapest_split(linear[used], square[used], per_feed[used], (size * levels)[used].astype(float), need)
        if f is None:
            return None
        flow = np.zeros(count)
        flow[used] = f
        return {"energy": energy(flow, np.asarray(on, float)), "product_yield": float(per_feed @ flow / flow.sum())}

    def minlp():
        found = [r for r in (solve(np.array(on)) for on in itertools.product((0, 1), repeat=count)) if r]
        return min(found, key=lambda r: r["energy"]), 0

    m = Model()
    level, on = [m.whole(f"level{j}", levels) for j in range(count)], [m.bit(f"on{j}") for j in range(count)]
    m.add(_total(level[j] * int(gain[j]) for j in range(count)), ">=", need)
    for j in range(count):
        m.add(level[j] - on[j] * levels, "<=", 0)
        m.cost(on[j] * float(fixed[j]) + level[j] * float(linear[j] * size[j]))
        m.cost_product(level[j], level[j], float(square[j] * size[j] ** 2))

    def measure(v):
        flow = np.array([level[j].value(v) * size[j] for j in range(count)])
        return {"energy": energy(flow, np.array([on[j].value(v) for j in range(count)])), "product_yield": float(per_feed @ flow / max(flow.sum(), 1e-9))}
    return Instance({"linear": linear, "square": square, "fixed": fixed, "gain": gain, "size": size, "need": need}, m.problem(), measure, minlp,
                    lambda v: solve(np.array([on[j].value(v) for j in range(count)])))


@case("IND-046", "Pipeline scheduling", "energy, lowest_tank_level", "low", "MINLP (all pump choices, convex program for each)", "hybrid")
def pipeline(rng):
    periods, pumps, top, tank, begin = 4, 3, 6, 4, 2
    demand, idle, friction = _ints(rng, 1, 5, periods), 4.0, 0.25
    whole = lambda q: (min(range(1, pumps + 1), key=lambda n: (n * idle + friction * q ** 3 / n ** 2, n)) if q else 0)
    energy = lambda q, n: n * idle + friction * q ** 3 / n ** 2 if n else 0.0

    def solve(n):
        n = np.asarray(n)
        run, high = np.flatnonzero(n), np.where(n > 0, 2.0 * n, 0.0)
        stock = begin - np.cumsum(demand)
        lower = np.tril(np.ones((periods, periods)))[:, run]
        if (stock + np.cumsum(high) < -1e-9).any() or not len(run) and (stock < 0).any():
            return None
        if not len(run):
            return {"energy": 0.0, "lowest_tank_level": float(stock.min())}
        r = minimize(lambda q: friction * (q ** 3 / n[run] ** 2).sum(), high[run] * 0.9, jac=lambda q: 3 * friction * q ** 2 / n[run] ** 2, bounds=[(0, h) for h in high[run]], method="SLSQP",
                     constraints=[{"type": "ineq", "fun": lambda q: stock + lower @ q, "jac": lambda q: lower}, {"type": "ineq", "fun": lambda q: tank - stock - lower @ q, "jac": lambda q: -lower}], options={"ftol": 1e-10, "maxiter": 200})
        level = stock + lower @ r.x
        if level.min() < -1e-6 or level.max() > tank + 1e-6:
            return None
        return {"energy": float(r.fun + n.sum() * idle), "lowest_tank_level": float(level.min())}

    def minlp():
        return min((r for r in map(solve, itertools.product(range(pumps + 1), repeat=periods)) if r), key=lambda r: r["energy"]), 0

    m = Model()
    x = {(t, q): m.bit(f"x{t}.{q}") for t in range(periods) for q in range(top + 1)}
    level, levels = Expr(k=begin), []
    _one_each(m, x, periods, top + 1)
    for t in range(periods):
        level = level + _total(x[t, q] * q for q in range(top + 1)) - int(demand[t])
        levels.append(level)
        m.add(level, ">=", 0)
        m.add(level, "<=", tank)
    m.cost(_total(e * energy(q, whole(q)) for (_, q), e in x.items()))
    plan = lambda v: [max(range(top + 1), key=lambda q: x[t, q].value(v)) for t in range(periods)]
    return Instance({"demand": demand, "idle": idle, "friction": friction, "tank": tank, "begin": begin}, m.problem(),
                    lambda v: {"energy": float(sum(energy(q, whole(q)) for q in plan(v))), "lowest_tank_level": min(w.value(v) for w in levels)}, minlp, lambda v: solve([whole(q) for q in plan(v)]))


# ------------------------------------------------------------------ routes
def _tours(distance, load, capacity, cost):
    """Every set of stops that fits into a vehicle, with its best order. ``cost(order)`` is the price of one tour."""
    n = len(load)
    out = {}
    for size in range(1, n + 1):
        for stops in itertools.combinations(range(n), size):
            if load[list(stops)].sum() <= capacity:
                out[stops] = min((cost(order), order) for order in itertools.permutations(stops))
    return out


def _length(distance, order):
    path = (0, *(i + 1 for i in order), 0)
    return int(sum(distance[a, b] for a, b in zip(path, path[1:])))


def _spoiled(distance, order, rate):
    clock, lost, here = 0, 0, 0
    for i in order:
        clock += int(distance[here, i + 1])
        lost += int(rate[i]) * clock
        here = i + 1
    return lost


def _ortools_routes(distance, load, capacity, vehicles, *, rate=None, fine=None, solutions=300):
    """OR-Tools routing with guided local search, stopped after a number of solutions."""
    try:
        from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    except ImportError as exc:
        raise SolverUnavailableError('this baseline needs OR-Tools: pip install "sansqrit[ortools]"') from exc
    n = len(load)
    place = pywrapcp.RoutingIndexManager(n + 1, vehicles, 0)
    model = pywrapcp.RoutingModel(place)
    ride = model.RegisterTransitCallback(lambda a, b: int(distance[place.IndexToNode(a), place.IndexToNode(b)]))
    model.SetArcCostEvaluatorOfAllVehicles(ride)
    weigh = model.RegisterUnaryTransitCallback(lambda a: int(load[place.IndexToNode(a) - 1]) if place.IndexToNode(a) else 0)
    model.AddDimension(weigh, 0, int(capacity), True, "load")
    if rate is not None:
        model.AddDimension(ride, 0, int(distance.sum()), True, "clock")
        clock = model.GetDimensionOrDie("clock")
        for i in range(n):
            clock.SetCumulVarSoftUpperBound(place.NodeToIndex(i + 1), 0, int(rate[i]))
    if fine is not None:
        for i in range(n):
            model.AddDisjunction([place.NodeToIndex(i + 1)], int(fine[i]))
    s = pywrapcp.DefaultRoutingSearchParameters()
    s.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    s.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    s.solution_limit, s.time_limit.seconds = solutions, 5
    r = model.SolveWithParameters(s)
    if r is None:
        raise ValidationError("OR-Tools found no route plan")
    plan = []
    for v in range(vehicles):
        i, order = model.Start(v), []
        while not model.IsEnd(i):
            if place.IndexToNode(i):
                order.append(place.IndexToNode(i) - 1)
            i = r.Value(model.NextVar(i))
        if order:
            plan.append(tuple(order))
    return plan


def _routing(rng, price, measure, *, optional=False, extra=None, fixed=0, baseline=True):
    n, capacity = 6, 6
    place = rng.integers(0, 21, (n + 1, 2))
    distance = np.rint(np.linalg.norm(place[:, None] - place[None], axis=2)).astype(int)
    load = _ints(rng, 1, 4, n)
    more = extra(rng, n) if extra else None
    vehicles = len(_first_fit(load, capacity)) + (0 if optional else 1)
    tours = _tours(distance, load, capacity, lambda order: fixed + price(distance, order, more))
    m = Model()
    x = {stops: m.bit("tour" + ".".join(map(str, stops))) for stops in tours}
    for i in range(n):
        m.add(_total(e for stops, e in x.items() if i in stops), "<=" if optional else "==", 1)
    m.add(_total(x.values()), "<=", vehicles)
    m.cost(_total(e * (tours[k][0] - (int(more[list(k)].sum()) if optional else 0)) for k, e in x.items()) + (int(more.sum()) if optional else 0))
    result = lambda plan: measure(distance, plan, more, n)

    def ortools():
        plan = _ortools_routes(distance, load, capacity, vehicles, rate=None if optional else more, fine=more if optional else None)
        stops = sorted(i for order in plan for i in order)
        wrong = sum(load[list(order)].sum() > capacity for order in plan) + (len(set(stops)) != len(stops)) + (not optional and len(stops) != n)
        return result(plan), int(wrong)
    data = {"distance": distance, "load": load, "capacity": capacity, "vehicles": vehicles, "extra": more}
    return Instance(data, m.problem(), lambda v: result([tours[k][1] for k in _chosen(x, v)]), ortools if baseline else None)


def _first_fit(load, capacity):
    bins = []
    for w in sorted(map(int, load), reverse=True):
        for k, b in enumerate(bins):
            if b + w <= capacity:
                bins[k] += w
                break
        else:
            bins.append(w)
    return bins


@case("IND-051", "Vehicle routing", "distance, vehicles", "low", "OR-Tools routing")
def vehicle_routing(rng):
    return _routing(rng, lambda d, o, _: _length(d, o), lambda d, plan, _, n: {"distance": float(sum(_length(d, o) for o in plan)), "vehicles": float(len(plan))})


@case("IND-088", "Cold chain routing", "total_cost, spoilage, distance", "low", "OR-Tools routing")
def cold_chain(rng):
    def measure(d, plan, rate, n):
        lost, way = sum(_spoiled(d, o, rate) for o in plan), sum(_length(d, o) for o in plan)
        return {"total_cost": float(lost + way), "spoilage": float(lost), "distance": float(way)}
    return _routing(rng, lambda d, o, rate: _length(d, o) + _spoiled(d, o, rate), measure, extra=lambda rng, n: _ints(rng, 0, 3, n))


@case("IND-093", "Waste collection", "cost_with_penalties, distance, bins_served", "low", "OR-Tools routing")
def waste(rng):
    def measure(d, plan, fine, n):
        served = {i for o in plan for i in o}
        way = sum(_length(d, o) for o in plan)
        return {"cost_with_penalties": float(way + sum(int(fine[i]) for i in range(n) if i not in served)), "distance": float(way), "bins_served": len(served) / n}
    return _routing(rng, lambda d, o, _: _length(d, o), measure, optional=True, extra=lambda rng, n: _ints(rng, 5, 40, n))


@case("IND-070", "Last-mile batching", "cost_per_delivery, batches", "low", "CP-SAT (OR-Tools)")
def batching(rng):
    return _routing(rng, lambda d, o, _: _length(d, o), lambda d, plan, _, n: {"cost_per_delivery": sum(10 + _length(d, o) for o in plan) / n, "batches": float(len(plan))}, fixed=10, baseline=False)
