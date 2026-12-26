"""Alpha 39: limits on time and memory for planning a request and for running a job."""
import os
import secrets
import subprocess
import sys
import threading
import time

import pytest

from sansqrit.admission_a39 import Planner, TooManyRequests
from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.gateway_a39 import _Call

BAG = {"values": [6, 5], "weights": [3, 2], "capacity": 4}
HUGE = {"staff": ["A", "B", "C"], "shifts": ["day"], "demand": 1, "days": 1_000_000_000}
PROGRAM = """
import sys
from sansqrit.isolation_a22 import cap_memory
a = bytearray(150 << 20)
if not cap_memory(100 << 20):
    print("no limit here"); sys.exit()
b = bytearray(50 << 20)
try:
    c = bytearray(200 << 20)
    print("not limited")
except MemoryError:
    del b
    print("limited", len(bytearray(40 << 20)) >> 20)
"""


@pytest.fixture(scope="module")
def planner():
    p = Planner(seconds=2.0, memory_bytes=300 << 20, patience=30.0)
    yield p
    p.close()
    assert not p._all


def test_a_process_can_limit_its_own_memory():
    out = subprocess.run([sys.executable, "-c", PROGRAM], capture_output=True, text=True, timeout=120).stdout.strip()
    assert out == ("no limit here" if sys.platform == "darwin" else "limited 40")


def test_plans_are_those_of_the_library(planner):
    from sansqrit.registry import REGISTRY
    mine, here = planner.plan("a", "optimization.knapsack", BAG, {"seed": 1}), REGISTRY.plan("optimization.knapsack", **BAG, seed=1).to_dict()
    assert mine["resources"] == here["resources"] and mine["solver"] == here["solver"] and mine["cost"] == here["cost"]
    with pytest.raises(ValidationError):
        planner.plan("a", "optimization.knapsack", {**BAG, "weights": [1]}, {})


def test_a_plan_without_end_is_stopped_and_the_next_one_works(planner):
    planner.plan("a", "optimization.knapsack", BAG, {})  # the process runs
    start = time.monotonic()
    with pytest.raises(ResourceLimitExceeded) as info:
        planner.plan("a", "health.staff_rostering", HUGE, {})
    assert not isinstance(info.value, TooManyRequests) and time.monotonic() - start < 15
    assert planner.plan("b", "optimization.knapsack", BAG, {})["resources"]["variables"] == 2


def test_one_person_cannot_take_all_places():
    p = Planner(seconds=8.0, memory_bytes=2 << 30, processes=2, patience=1.0)
    try:
        for who in ("ana", "ben"):
            p.plan(who, "optimization.knapsack", BAG, {})
        seen = []

        def huge():
            try:
                p.plan("ana", "health.staff_rostering", HUGE, {})
            except ResourceLimitExceeded as exc:
                seen.append(type(exc))
        threads = [threading.Thread(target=huge) for _ in range(4)]  # the others are refused, because the first one was stopped
        for t in threads:
            t.start()
        time.sleep(0.3)
        assert p.plan("ben", "optimization.knapsack", BAG, {})["resources"]["variables"] == 2
        for t in threads:
            t.join()
        assert len(seen) == 4 and TooManyRequests in seen and p._people == {}
    finally:
        p.close()
    with pytest.raises(TooManyRequests, match="stopping"):
        p.plan("ben", "optimization.knapsack", BAG, {})


@pytest.mark.parametrize("bad", [{"seconds": 0}, {"seconds": 1e9}, {"memory_bytes": 1}, {"processes": 0}])
def test_limits_of_a_planner_are_checked(bad):
    with pytest.raises(ValidationError):
        Planner(**bad)


def test_a_job_that_needs_more_memory_than_allowed_fails_with_a_reason(monkeypatch):
    def run(name, inputs, **options):
        raise MemoryError
    monkeypatch.setattr("sansqrit.gateway_a39.REGISTRY.run", run)
    with pytest.raises(ResourceLimitExceeded, match="more than 64 MiB"):
        _Call().execute({"function": "optimization.knapsack", "inputs": BAG, "options": {}, "memory": 64 << 20}, None, None)


GREEDY = """
from sansqrit.contracts import ExecutionMode, FunctionManifest, ParameterSpec, Plan
from sansqrit.registry import REGISTRY, DecisionFunction


class Greedy(DecisionFunction):
    manifest = FunctionManifest(name="test.greedy", version="1.0.0", title="t", description="d", domain="test", inputs=(ParameterSpec("mib", "int"),))

    def plan(self, inputs, request):
        return Plan(function="test.greedy", function_version="1.0.0", mode=ExecutionMode.CLASSICAL, solver="none", baseline_solver=None)

    def execute(self, inputs, request, plan):
        return len(bytearray(inputs["mib"] << 20))


def register():
    if "test.greedy" not in REGISTRY.names():
        REGISTRY.register(Greedy())
"""


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS has no such limit")
def test_the_limit_holds_in_the_process_of_a_job(tmp_path, monkeypatch):
    """The whole way: queue, process of the attempt, function. The plan says nothing about the memory that the function takes."""
    from sansqrit.gateway_a39 import Gateway, Limits
    from sansqrit.registry import REGISTRY
    (tmp_path / "greedy_for_a39.py").write_text(GREEDY, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), *filter(None, [os.environ.get("PYTHONPATH")])]))
    try:
        with Gateway(tmp_path / "s", secrets.token_bytes(32), limits=Limits(memory_bytes=200 << 20), workers=0, imports=("greedy_for_a39:register",)) as g:
            ana = g.sign_in(g.workspace.add_actor("acme", "ana", ["planner"]))
            id = g.submit(ana, "test.greedy", {"inputs": {"mib": 900}})["id"]
            g.queue.work_one()
            j = g.job(ana, id)
        assert j["state"] == "failed" and j["attempts"] == 1 and "more than 200 MiB" in j["error"]["message"] and j["charged"] == 0
    finally:
        for name in ("service.call", "test.greedy"):
            REGISTRY._entries.pop(name, None)


def test_who_sends_plans_that_must_be_stopped_has_to_pause(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr("sansqrit.admission_a39.time.monotonic", lambda: clock[0])
    p = Planner()
    for k, pause in enumerate((10, 20, 40)):
        p._note_stop(("evil", "ana"))
        with pytest.raises(TooManyRequests) as info:
            p._pause(("evil", "ana"))
        assert info.value.details["retry_after"] == pause + 1
        p._pause(("evil", "bob"))  # the first three of an organisation are its own people's affair
        clock[0] += pause
        p._pause(("evil", "ana"))
    p._note_stop(("evil", "carl"))
    with pytest.raises(TooManyRequests):
        p._pause(("evil", "bob"))
    p._pause(("good", "ana"))
    clock[0] += 601
    p._pause(("evil", "ana"))
    p._note_stop("someone")
    assert set(p._stopped) == {("person", "someone")}


def test_places_are_given_in_the_order_of_arrival():
    p, order, inside, go = Planner(processes=1, patience=30.0), [], threading.Event(), threading.Event()

    def turn(k):
        with p._turn(k):
            order.append(k)
            if not k:
                inside.set()
                go.wait(20)
    threads = [threading.Thread(target=turn, args=(k,)) for k in range(8)]
    threads[0].start()
    assert inside.wait(20)
    for k, t in enumerate(threads[1:]):
        t.start()
        while len(p._line) < k + 1:
            time.sleep(0.005)
    go.set()
    for t in threads:
        t.join()
    assert order == list(range(8)) and p._places == 1 and not p._line and not p._people
    p.patience = 0.05
    with p._turn("a"), pytest.raises(TooManyRequests), p._turn("b"):
        pass
    assert p._places == 1 and not p._line


def test_keys_of_tables_are_not_put_into_a_dict_by_the_service():
    """Multiples of 2^61 - 1 have the same hash. 20,000 of them took seconds in the process that serves everybody."""
    from sansqrit.contract_a39 import check_inputs, decode_inputs
    name, step, seen = "manufacturing.job_shop_scheduling", 2 ** 61 - 1, []
    for rows in ([[step, 1]], [[k + step // 2, 1] for k in range(20_000)], [[k * step, 1] for k in range(1, 20_001)]):  # to load everything, ordinary keys, bad keys
        inputs = {"jobs": [[[0, 1]]], "release_times": rows}
        start = time.perf_counter()
        check_inputs(name, inputs)
        with pytest.raises(ValidationError, match="at most 53 bits"):
            decode_inputs(name, inputs)
        seen.append(time.perf_counter() - start)
    assert seen[2] < 3 * seen[1] + 0.5
