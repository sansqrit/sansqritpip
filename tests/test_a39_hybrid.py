"""Alpha 39: hybrid runs that go on after a crash, other places when one is down, deadlines, and reuse of counts."""
import itertools
import json
import sqlite3
import subprocess
import sys
import time

import numpy as np
import pytest

from sansqrit import hybrid_a39 as hy
from sansqrit.errors import BudgetExceededError, JobStateError, JobTimeoutError, ResourceLimitExceeded, ValidationError, VerificationError
from sansqrit.hybrid_a39 import CountStore, HybridRun, IBMPlace, Offer, PlaceUnavailable, Policy, QueuePlace, SimulatorPlace, UnclearSubmission, chance_in_time, deadline_study, plan_deadline, run_hybrid
from sansqrit.operations_a39 import Residency
from sansqrit.quantum import CircuitIR, Parameter
from sansqrit.quantum.simulator import run_counts
from sansqrit.usage_a39 import UsageBook


class Crash(BaseException):
    """Stands for the end of the process: no handler for ordinary errors sees it."""


class Lab:
    """A place in memory. It keeps its jobs when the 'process' of the run ends, and can fail at every moment."""

    region, complete = "eu", True

    def __init__(self, name="lab", price=0.5, up=True):
        self.name, self._price, self.up, self.jobs, self.crash, self.slow, self.fate, self.calls = name, price, up, {}, None, False, "done", 0

    def _at(self, moment):
        if self.crash == moment:
            self.crash = None
            raise Crash(moment)

    def price(self, shots):
        return self._price

    def online(self):
        return self.up

    def calibration(self):
        return "v1"

    def submit(self, circuit, shots, tag):
        self.calls += 1
        self._at("before submit")
        assert tag not in {j["tag"] for j in self.jobs.values()}, "the same job was sent twice"
        self.jobs[f"{self.name}{len(self.jobs)}"] = {"tag": tag, "counts": run_counts(circuit, shots=shots, seed=len(self.jobs)), "state": "running" if self.slow else self.fate}
        self._at("after submit")
        return f"{self.name}{len(self.jobs) - 1}"

    def find(self, tag):
        return next((k for k, j in self.jobs.items() if j["tag"] == tag), None)

    def state(self, job):
        self._at("while waiting")
        return self.jobs[job]["state"]

    def counts(self, job):
        self._at("before counts")
        return self.jobs[job]["counts"]

    def charge(self, job, shots):
        return self._price

    def cancel(self, job):
        self.jobs[job]["state"] = "cancelled"


def turn(angle):
    return CircuitIR(1, 1).ry(angle, 0).measure([0], [0])


def climb(run):
    """Three measurements, each chosen by the one before."""
    angle, path = run.keep("start", lambda: float(np.random.default_rng().uniform(0.2, 0.4))), []
    for _ in range(3):
        angle += 0.5 * run.measure(turn(angle), shots=200).get("0", 0) / 200
        path.append(angle)
    return path


@pytest.fixture
def book(tmp_path):
    b = UsageBook(tmp_path / "usage.db")
    b.set_budget("acme", "10")
    return b


@pytest.mark.parametrize("moment", ["before submit", "after submit", "while waiting", "before counts"])
def test_an_interrupted_run_goes_on_and_pays_once(tmp_path, book, moment):
    lab, options = Lab(), {"book": book, "tenant": "acme", "sleep": lambda s: None}
    lab.crash = moment
    with pytest.raises(Crash):
        run_hybrid(tmp_path / "r.db", "one", climb, places=[lab], **options)
    first = HybridRun(tmp_path / "r.db", "one", [lab], **options).report()
    out = run_hybrid(tmp_path / "r.db", "one", climb, places=[lab], **options)
    r = HybridRun(tmp_path / "r.db", "one", [lab], **options).report()
    assert len(lab.jobs) == 3 and r["measurements"] == 3 and r["cost"] == 1.5 and first["measurements"] == 0
    assert book.report("acme")["charged"] == 1.5 and book.report("acme")["reserved"] == 0
    assert run_hybrid(tmp_path / "r.db", "one", lambda run: 1 / 0, places=[lab], **options) == out  # a finished run is not run again


def test_a_crash_at_every_single_step_gives_the_result_of_an_undisturbed_run(tmp_path):
    """The start value comes from outside, so it must be the stored one after each of the crashes."""
    lab, starts = Lab(), itertools.count()

    def work(run):
        angle = run.keep("start", lambda: 0.3 + 0.01 * next(starts))
        run_steps = [angle]
        for k in range(3):
            if k not in seen:
                seen.add(k)
                raise Crash
            run_steps.append(run.measure(turn(angle), shots=100).get("1", 0))
        return run_steps
    seen, tries = set(), 0
    while True:
        tries += 1
        try:
            out = run_hybrid(tmp_path / "r.db", "one", work, places=[lab])
            break
        except Crash:
            pass
    clean = Lab()
    assert tries == 4 and lab.calls == 3 and out[0] == 0.3 and out == run_hybrid(tmp_path / "r.db", "two", lambda run: [0.3, *(run.measure(turn(0.3), shots=100).get("1", 0) for _ in range(3))], places=[clean])


def test_a_killed_process_leaves_a_run_that_another_one_finishes(tmp_path):
    """A real process with a real device queue is ended in the middle, without any clean-up."""
    program = tmp_path / "program.py"
    program.write_text('''
import json, os, sys
from sansqrit import hybrid_a39 as hy
from sansqrit.device_a24 import DeviceRecord
from sansqrit.device_profile import DeviceProfile
from sansqrit.devices_a32 import DeviceQueue
from sansqrit.quantum import CircuitIR
from sansqrit.usage_a39 import UsageBook
hy._LEASE = 2.0
if __name__ == "__main__":
    d = {"I": 1e-6, "X": 5e-8, "SX": 5e-8, "Rz": 1e-9, "CNOT": 4e-7, "H": 5e-8, "Sdg": 1e-9}
    device = DeviceRecord("example", "1", DeviceProfile("line", 2, tuple(d), ((0, 1),), d, (1e-3,) * 2, (1e-3,) * 2, {}), ((0.0, 0.0),) * 2)
    book = UsageBook("usage.db")
    with DeviceQueue("lab.db", device) as queue:
        place = hy.QueuePlace("lab", queue, per_job="0.10", per_shot="0.001")
        class Killed(hy.QueuePlace):
            def submit(self, *a):
                super().submit(*a)
                os._exit(7)
        if sys.argv[1] == "kill":
            place.__class__ = Killed
        work = lambda run: [run.measure(CircuitIR(2, 2).h(0).cx(0, 1).measure([0, 1], [0, 1]), shots=100), run.measure(CircuitIR(1, 1).x(0).measure([0], [0]), shots=50)]
        out = hy.run_hybrid("runs.db", "bell", work, places=[place], book=book, tenant="acme")
        with queue.database._lock:
            n = queue.database._conn.execute("SELECT COUNT(*) FROM queue").fetchone()[0]
    print(json.dumps([out, n, book.report("acme")["charged"], book.report("acme")["reserved"]]))
''', encoding="utf-8")
    ran = lambda how: subprocess.run([sys.executable, "-W", "ignore", str(program), how], cwd=tmp_path, capture_output=True, text=True, timeout=240)  # noqa: E731
    assert ran("kill").returncode == 7
    time.sleep(2.1)  # until the right of the dead process has ended
    again = ran("go on")
    assert again.returncode == 0, again.stderr[-1500:]
    (bell, one), jobs, charged, reserved = json.loads(again.stdout)
    assert set(bell) <= {"00", "11"} and sum(bell.values()) == 100 and sum(one.values()) == 50 and one["1"] > 40  # the device model has noise
    assert jobs == 2 and (charged, reserved) == (0.35, 0.0)  # 0.10 + 0.1 and 0.10 + 0.05


def test_a_run_belongs_to_one_process_at_a_time_also_in_long_steps(tmp_path, monkeypatch):
    monkeypatch.setattr(hy, "_LEASE", 0.4)
    lab = Lab()

    def work(run):
        time.sleep(1.0)  # longer than the lease; it is renewed in the background
        with pytest.raises(JobStateError, match="another process"):
            run_hybrid(tmp_path / "r.db", "one", climb, places=[lab])
        return "done"
    assert run_hybrid(tmp_path / "r.db", "one", work, places=[lab]) == "done"


def test_a_program_that_does_something_else_after_the_restart_is_stopped(tmp_path):
    lab = Lab()

    def first(run):
        run.measure(turn(0.1), shots=10)
        raise Crash
    with pytest.raises(Crash):
        run_hybrid(tmp_path / "r.db", "one", first, places=[lab])
    with pytest.raises(VerificationError, match="step 1"):
        run_hybrid(tmp_path / "r.db", "one", lambda run: run.measure(turn(0.2), shots=10), places=[lab])
    with pytest.raises(VerificationError, match="step 1"):
        run_hybrid(tmp_path / "r.db", "one", lambda run: run.keep("x", lambda: 1), places=[lab])
    assert len(lab.jobs) == 1


# ------------------------------------------------------------------ other places
def test_when_a_place_fails_the_next_one_measures_and_only_that_one_is_paid(tmp_path, book):
    down, broken, good = Lab("down", up=False), Lab("broken"), Lab("good", price=0.7)
    broken.fate = "failed"
    run = HybridRun(tmp_path / "r.db", "one", [down, broken, good], book=book, tenant="acme")
    out = run.measured(turn(0.3), shots=100)
    assert out["place"] == "good" and [p["place"] for p in out["passed_over"]] == ["down", "broken"] and "out of service" in out["passed_over"][0]["why"]
    assert not down.jobs and len(broken.jobs) == len(good.jobs) == 1
    r = book.report("acme", by=("function",))
    assert r["charged"] == 0.7 and r["reserved"] == 0 and {x["function"]: x["charged"] for x in r["rows"]} == {"measure:broken": 0, "measure:good": 0.7}


def test_a_slow_job_is_cancelled_before_another_place_is_asked(tmp_path, book):
    slow, good = Lab("slow"), Lab("good")
    slow.slow = True
    run = HybridRun(tmp_path / "r.db", "one", [slow, good], policy=Policy(max_wait=0.05), book=book, tenant="acme")
    out = run.measured(turn(0.3), shots=10)
    assert out["place"] == "good" and slow.jobs["slow0"]["state"] == "cancelled" and "too long" in out["passed_over"][0]["why"] and book.report("acme")["charged"] == 0.5


def test_no_second_job_while_the_first_cannot_be_cancelled(tmp_path, monkeypatch):
    stuck, good = Lab("stuck"), Lab("good")
    stuck.slow, stuck.cancel = True, lambda job: None
    now = itertools.count(0, 20)
    monkeypatch.setattr(hy.time, "monotonic", lambda: float(next(now)))
    with pytest.raises(JobTimeoutError, match="neither finishes nor cancels"):
        HybridRun(tmp_path / "r.db", "one", [stuck, good], policy=Policy(max_wait=30), sleep=lambda s: None).measure(turn(0.3), shots=10)
    assert not good.jobs


@pytest.mark.parametrize("policy, word", [(Policy(max_price=0.4), "costs 0.5"), (Policy(regions=("us",)), "region eu is not allowed")])
def test_a_policy_is_never_passed(tmp_path, policy, word):
    lab = Lab()
    with pytest.raises(PlaceUnavailable, match=word):
        HybridRun(tmp_path / "r.db", "one", [lab], policy=policy, sleep=lambda s: None).measure(turn(0.3), shots=10)
    assert not lab.calls


def test_residency_and_budget_hold_for_runs(tmp_path, book):
    lab, far = Lab(), Lab("far")
    far.region = "us"
    places = Residency("eu", {"acme": ("eu",), "other": ("us",)})
    run = HybridRun(tmp_path / "r.db", "one", [far, lab], residency=places, book=book, tenant="acme")
    assert run.measured(turn(0.3), shots=10)["place"] == "lab" and not far.calls
    book.set_budget("acme", "0.9")
    with pytest.raises(BudgetExceededError):
        run.measure(turn(0.4), shots=10)
    assert len(lab.jobs) == 1


def test_a_run_can_be_kept_on_one_device(tmp_path):
    a, b = Lab("a"), Lab("b")
    run = HybridRun(tmp_path / "r.db", "one", [a, b], policy=Policy(other_place=False, tries=2), sleep=lambda s: None)
    run.measure(turn(0.1), shots=10)
    a.up = False
    with pytest.raises(PlaceUnavailable):
        run.measure(turn(0.2), shots=10)
    assert not b.calls and run.report()["one_device"]
    mixed = HybridRun(tmp_path / "r.db", "two", [a, b])
    mixed.measure(turn(0.1), shots=10)
    a.up = True
    mixed.measure(turn(0.2), shots=10)
    assert mixed.report()["places"] == ["a", "b"] and not mixed.report()["one_device"]


def test_an_unclear_submission_is_never_repeated_by_itself(tmp_path, book):
    lab = Lab()
    lab.complete = False
    sent, lost = lab.submit, []

    def submit(circuit, shots, tag):
        sent(circuit, shots, tag)
        lost.append(lab.jobs.popitem())  # the answer is lost, and the list of the provider does not show the job yet
        raise ConnectionResetError
    lab.submit = submit
    options = {"book": book, "tenant": "acme"}
    work = lambda run: run.measure(turn(0.3), shots=10)  # noqa: E731
    with pytest.raises(UnclearSubmission) as info:
        run_hybrid(tmp_path / "r.db", "one", work, places=[lab], **options)
    with pytest.raises(UnclearSubmission):
        run_hybrid(tmp_path / "r.db", "one", work, places=[lab], **options)
    assert len(lost) == 1 and book.report("acme")["reserved"] == 0.5  # the money stays held as long as the job may exist
    lab.jobs.update(lost)
    HybridRun(tmp_path / "r.db", "one", [lab], **options).settle_unclear(info.value.details["tag"], lost[0][0])
    assert sum(run_hybrid(tmp_path / "r.db", "one", work, places=[lab], **options).values()) == 10
    assert len(lost) == 1 and book.report("acme")["charged"] == 0.5
    with pytest.raises(ValidationError):
        HybridRun(tmp_path / "r.db", "one", [lab], **options).settle_unclear(info.value.details["tag"], None)


def test_wrong_counts_are_not_taken(tmp_path):
    lab = Lab()
    lab.counts = lambda job: {"0": 9}
    with pytest.raises(VerificationError, match="9 instead of 10"):
        HybridRun(tmp_path / "r.db", "one", [lab]).measure(turn(0.3), shots=10)


def test_an_ibm_place_against_the_stand_in(tmp_path):
    from test_a32_ibm import FakeIBM
    ibm = FakeIBM()
    try:
        client = ibm.connect(tmp_path)
        place = IBMPlace("ibm", client, "test_small", region="us", per_second="1.60", max_seconds=5)
        run = HybridRun(tmp_path / "r.db", "one", [place], sleep=lambda s: None)
        out = run.measured(CircuitIR(2, 2).h(0).cx(0, 1).measure([0, 1], [0, 1]), shots=200)
        assert set(out["counts"]) <= {"00", "11"} and out["cost"] == 8.0 and len(ibm.jobs) == 1
        assert place.find(run.report()["jobs"][0]["tag"]) == out["job"] and place.find("another") is None
        ibm.queues["test_small"] = (0, "paused")
        with pytest.raises(PlaceUnavailable, match="out of service"):
            run.measure(turn(0.1), shots=10)
        ibm.queues["test_small"] = (0, "online")
        ibm.key = "another"  # the key was withdrawn, and the old token has ended
        ibm.tokens.append("newer")
        with pytest.raises(PlaceUnavailable):
            HybridRun(tmp_path / "r.db", "two", [place], policy=Policy(tries=1)).measure(turn(0.1), shots=10)
        assert len(ibm.jobs) == 1
        client.close()
    finally:
        ibm.shutdown()
        ibm.server_close()


# ------------------------------------------------------------------ deadlines
def test_the_chance_is_a_limit_that_can_be_relied_on():
    from scipy.stats import binom
    assert chance_in_time(Offer("a", (1.0,) * 28, 0, 1), 5)["at_least"] < 0.9 < chance_in_time(Offer("a", (1.0,) * 29, 0, 1), 5)["at_least"]
    r = chance_in_time(Offer("a", (1.0,) * 45 + (9.0,) * 5, 0, 1), 5)
    assert r["observed"] == 0.9 and abs(binom.sf(44, 50, r["at_least"]) - 0.05) < 1e-9  # definition of the Clopper-Pearson limit
    assert chance_in_time(Offer("a", (), 0, 1), 5)["at_least"] == 0


def test_the_cheapest_place_that_is_quick_enough_is_chosen():
    offers = [Offer("cheap", (100.0,) * 60, 10, 1), Offer("middle", (30.0,) * 60, 10, 2), Offer("dear", (1.0,) * 60, 10, 9)]
    pick = lambda s, **k: plan_deadline(offers, s, **k)  # noqa: E731
    assert [pick(s)["place"] for s in (200, 60, 20)] == ["cheap", "middle", "dear"]
    r = pick(20, budget=5)
    assert not r["meets"] and "budget" in r["table"][2]["why_not"] and r["place"] == "cheap"
    assert plan_deadline([Offer("new", (1.0,) * 5, 1, 1)], 100)["meets"] is False  # five observations do not carry a promise
    assert plan_deadline([Offer("off", (1.0,) * 60, 1, 1, online=False)], 100)["place"] is None
    for bad in ([], [offers[0], offers[0]], [Offer("a", (float("nan"),), 1, 1)]):
        with pytest.raises(ValidationError):
            plan_deadline(bad, 10)


def test_waits_of_earlier_runs_feed_the_planner(tmp_path):
    lab = Lab()
    h = HybridRun(tmp_path / "r.db", "one", [lab])
    for k in range(30):
        h.measure(turn(0.1 + k / 100), shots=10)
    waits = hy.seen_waits(tmp_path / "r.db", "lab")
    assert len(waits) == 30 and 0 <= min(waits) and max(waits) < 30 and hy.seen_waits(tmp_path / "r.db", "other") == ()
    assert plan_deadline([Offer("lab", waits, 0, 1)], 60)["meets"] and not plan_deadline([Offer("lab", waits[:9], 0, 1)], 60)["meets"]


def test_promised_deadlines_are_kept_on_waits_that_follow_the_past():
    rng = np.random.default_rng(5)
    waits = {"a": rng.lognormal(5, 1, 1500), "b": rng.lognormal(4, 0.6, 1500), "c": rng.lognormal(2, 0.5, 1500)}
    r = deadline_study(waits, run_seconds=5, prices={"a": 1, "b": 2, "c": 10}, seconds=(60, 200, 900, 2000))
    p, cheap, fast = r["planner"], r["cheapest"], r["shortest wait"]
    assert p["share_in_time"] >= 0.9 > cheap["share_in_time"] and p["mean_cost"] < 0.6 * fast["mean_cost"] and p["jobs"] + r["declined"] == 4 * 1440


# ------------------------------------------------------------------ reuse
def test_counts_are_measured_once_per_circuit_values_place_and_calibration(tmp_path):
    theta, lab = Parameter("theta"), Lab()
    template = CircuitIR(1, 1).ry(theta, 0).measure([0], [0])
    store = CountStore(tmp_path / "c.db")
    first = store.counts(template, {"theta": 0.4}, lab, shots=300)
    again = store.counts(template, {"theta": 0.4}, lab, shots=300)
    assert first["counts"] == again["counts"] and again["measured_now"] == 0 == again["cost"] and len(lab.jobs) == 1
    more = store.counts(template, {"theta": 0.4}, lab, shots=500)
    assert more["measured_now"] == 200 and more["shots"] == 500 == sum(more["counts"].values())
    assert store.counts(template, {"theta": 0.41}, lab, shots=300)["measured_now"] == 300
    lab.calibration = lambda: "v2"
    assert store.counts(template, {"theta": 0.4}, lab, shots=300)["measured_now"] == 300
    assert store.counts(template, {"theta": 0.4}, Lab("other"), shots=300)["measured_now"] == 300
    assert store.counts(template, {"theta": 0.4}, lab, shots=300, fresh=True)["measured_now"] == 300
    old = CountStore(tmp_path / "c.db", max_age=0)
    assert old.counts(template, {"theta": 0.4}, lab, shots=300)["measured_now"] == 300
    assert store.total.asked == 2300 and store.total.measured == 1700
    with pytest.raises(ValidationError):
        store.counts(template, None, lab, shots=10)


def test_reused_counts_agree_with_the_exact_probability(tmp_path):
    lab, store = Lab(), CountStore(tmp_path / "c.db")
    for shots in (1000, 4000, 9000):
        r = store.counts(turn(1.0), None, lab, shots=shots)
        p = np.sin(0.5) ** 2
        assert abs(r["counts"]["1"] / shots - p) < 5 * np.sqrt(p * (1 - p) / shots)
    lab.fate = "failed"
    with pytest.raises(JobStateError):
        store.counts(turn(1.1), None, lab, shots=5)
    with sqlite3.connect(tmp_path / "c.db") as db:
        assert db.execute("SELECT COUNT(*) FROM counts").fetchone()[0] == 3  # nothing is stored for a failed job
    db.close()


# ------------------------------------------------------------------ what a review of the service found
def test_two_runs_of_one_name_in_two_files_do_not_share_jobs(tmp_path, book):
    lab = Lab()
    for k, angle in enumerate((0.3, 0.3)):
        run_hybrid(tmp_path / f"r{k}.db", "one", lambda run: run.measure(turn(angle), shots=10), places=[lab], book=book, tenant="acme")
    assert len(lab.jobs) == 2 and book.report("acme")["charged"] == 1.0


def test_simulated_runs_can_be_repeated(tmp_path):
    """The random id that keeps jobs apart must not change the numbers: same name and seed, same counts."""
    a, b, c = (run_hybrid(tmp_path / f"r{k}.db", "one", lambda run: [run.measure(turn(1.1), shots=200) for _ in range(2)], places=[SimulatorPlace(seed=seed)]) for k, seed in enumerate((3, 3, 4)))
    assert a == b != c and a[0] != a[1]


def test_jobs_of_a_simulator_end_with_its_process(tmp_path):
    a, b = SimulatorPlace("s"), SimulatorPlace("s")  # b stands for the place after a restart
    ids = {p.submit(turn(0.3), 10, f"t{k}") for p in (a, b) for k in range(2)}
    assert len(ids) == 4 and b.state(next(iter(a.jobs))) == "failed" and a.state(next(iter(a.jobs))) == "done"


@pytest.mark.parametrize("fate", ["done", "failed"])
def test_a_crash_before_or_after_every_account_and_record_step(tmp_path, monkeypatch, fate):
    """The process ends before or after each write of the run and of the usage book in turn; the next one must finish with one charge."""
    for method in ("reserve", "sent", "settle", "release", "_mark", "_store"):
        for after in (False, True):
            home = tmp_path / f"{method.strip('_')}{after}"
            home.mkdir()
            book, bad, lab, left = UsageBook(home / "usage.db"), Lab("bad"), Lab(), [1]
            bad.fate = "failed"
            places = [bad, lab] if fate == "failed" else [lab]
            owner = HybridRun if method.startswith("_") else UsageBook
            real = getattr(owner, method)

            def once(self, *a, **k):
                if left and not after:
                    left.pop()
                    raise Crash
                out = real(self, *a, **k)
                if left:
                    left.pop()
                    raise Crash
                return out
            work, options = lambda run: run.measured(turn(0.3), shots=10)["place"], {"places": places, "book": book, "tenant": "acme", "sleep": lambda s: None}
            with monkeypatch.context() as m:
                m.setattr(owner, method, once)
                try:
                    run_hybrid(home / "r.db", "one", work, **options)
                except Crash:
                    pass
                assert not left or method == "release" and fate == "done"  # nothing is released if nothing fails
                assert run_hybrid(home / "r.db", "one", work, **options) == "lab"
            r = book.report("acme")
            assert (r["charged"], r["reserved"]) == (0.5, 0) and len(lab.jobs) == 1 and len(bad.jobs) in ((1, 2) if fate == "failed" else (0,)), (method, after)  # a place that failed may be asked again


@pytest.mark.parametrize("moment", ["settle", "done", "_store"])
def test_a_paid_step_is_delivered_although_the_place_forgot_the_job(tmp_path, book, monkeypatch, moment):
    """The jobs of a SimulatorPlace end with the process, so the counts must be kept before the payment."""
    left, mark, settle, store = [1], HybridRun._mark, UsageBook.settle, HybridRun._store

    def crash(when, real):
        def step(self, *a, **k):
            out = real(self, *a, **k) if when != "_store" else None
            if left and (when != "done" or a[1] == "done"):
                left.pop()
                raise Crash
            return out if when != "_store" else real(self, *a, **k)
        return step
    owner, name, real = {"settle": (UsageBook, "settle", settle), "done": (HybridRun, "_mark", mark), "_store": (HybridRun, "_store", store)}[moment]
    options, work = {"book": book, "tenant": "acme"}, lambda run: run.measure(turn(0.3), shots=10)  # noqa: E731
    with monkeypatch.context() as m:
        m.setattr(owner, name, crash(moment, real))
        with pytest.raises(Crash):
            run_hybrid(tmp_path / "r.db", "one", work, places=[SimulatorPlace("s", per_job="0.5")], **options)
    dearer = SimulatorPlace("s", per_job="0.9")
    assert sum(run_hybrid(tmp_path / "r.db", "one", work, places=[dearer], **options).values()) == 10
    assert dearer.jobs == {} and book.report("acme")["charged"] == 0.5 and book.report("acme")["reserved"] == 0


def test_a_place_with_a_full_line_is_passed_over(tmp_path, book):
    full, good = Lab("full"), Lab("good")

    def submit(circuit, shots, tag):
        raise ResourceLimitExceeded("100 jobs are waiting already")
    full.submit = submit
    out = HybridRun(tmp_path / "r.db", "one", [full, good], book=book, tenant="acme").measured(turn(0.3), shots=10)
    assert out["place"] == "good" and "did not take the job" in out["passed_over"][0]["why"] and book.report("acme")["reserved"] == 0

    class Full:
        online = True

        def submit(self, *a, **k):
            raise ResourceLimitExceeded("100 jobs are waiting already")
    with pytest.raises(PlaceUnavailable, match="waiting already"):
        QueuePlace("q", Full()).submit(turn(0.3), 10, "t")
