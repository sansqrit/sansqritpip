"""Alpha 31: exact gates, formulas as data, expressions, tables, caches, widths, and the versions of optional packages."""
import base64
import json
import random
import subprocess
import sys
import threading
import time
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest

from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError, VerificationError
from sansqrit.quantum.circuit_ir import INSTRUCTION_SET, CircuitIR
from sansqrit.quantum.matrices import gate_matrix

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(0)


def z(*s):
    return rng.normal(size=s) + 1j * rng.normal(size=s)


# ------------------------------------------------------------------ exact numbers
def test_every_gate_is_exact_at_angles_that_are_fractions_of_pi():
    from sansqrit.exact_a31 import ExactArray, exact_gate
    r = np.random.default_rng(1)
    for g, (n, p) in INSTRUCTION_SET.items():
        for _ in range(4 if p else 1):
            a = tuple(F(int(r.integers(-512, 512)), int(2 ** r.integers(9))) for _ in range(p))
            m = exact_gate(g, a, n or 4)
            assert np.abs(m.to_complex() - gate_matrix(g, [float(x) * np.pi for x in a], n or 4)).max() < 1e-12, g
            assert m @ m.conj().T == ExactArray(np.eye(len(m.coef), dtype=int)[..., None] * np.array([1, 0, 0, 0])), g  # unitary, proved with integers


def test_exact_states_do_not_round():
    from sansqrit.exact_a31 import constants, cosine, exact_probabilities, exact_state, exactly_equal, number, read_angle, root, sine
    names = list(INSTRUCTION_SET)
    for s in range(4):
        r = np.random.default_rng(s)
        c = CircuitIR(6, global_phase=np.pi / 4)
        for _ in range(50):
            g = names[r.integers(len(names))]
            n, p = INSTRUCTION_SET[g]
            c.append(g, r.permutation(6)[:n or 4].tolist(), (r.integers(-16, 16, p) * np.pi / 8).tolist())
        v = exact_state(c)
        assert np.abs(v.to_complex() - c.statevector()).max() < 1e-12
        assert exact_probabilities(v).sum() == number(1)
    long = CircuitIR(1)
    for _ in range(400):
        long.h(0).append("T", [0])
    assert exact_probabilities(exact_state(long)).sum() == number(1)
    a, b = CircuitIR(1).append("S", [0]).h(0).append("S", [0]), CircuitIR(1).append("SXdg", [0])
    assert not exactly_equal(a, b) and exactly_equal(a, b, up_to_phase=True)
    assert "√2" in exact_state(CircuitIR(1).h(0)).text(0)
    assert complex(cosine(F(1, 8)).to_complex()) == pytest.approx(2 ** -.5) and complex(sine(F(1, 4)).to_complex()) == pytest.approx(1)
    assert root(F(1, 8)) @ root(F(1, 8)) == root(F(1, 4)) if root(0).shape else complex(root(F(1, 8)).to_complex()) == pytest.approx(np.exp(.25j * np.pi))
    assert all(np.isfinite(complex(x.to_complex())) for x in constants().values())
    assert read_angle(np.pi / 8) == F(1, 8)
    with pytest.raises(FeatureNotAvailableError, match="not a multiple"):
        read_angle(0.3)
    with pytest.raises(ValidationError):
        root(F(1, 3))
    with pytest.raises(ResourceLimitExceeded):
        exact_state(CircuitIR(20))


# ------------------------------------------------------------------ templates
def test_built_in_templates_calculate_what_they_say():
    from sansqrit.template_a31 import registry
    t = registry()
    a, b, c, d, x = z(3, 4), z(4, 5), z(4, 4), z(4, 4), z(4)
    want = {"matmul": ({"A": a, "B": b}, a @ b), "matvec": ({"A": a, "x": x}, a @ x), "kron": ({"A": a, "B": b}, np.kron(a, b)), "adjoint": ({"A": a}, a.conj().T),
            "conjugation": ({"U": a, "A": c}, a @ c @ a.conj().T), "commutator": ({"A": c, "B": d}, c @ d - d @ c), "circulant": ({"c": x, "x": c[0]}, np.fft.ifft(np.fft.fft(x) * np.fft.fft(c[0]))),
            "expectation": ({"A": c, "x": x}, x.conj() @ c @ x)}
    for name, (operands, right) in want.items():
        assert np.abs(t[name].evaluate(operands) - right).max() < 1e-12, name
    assert np.abs(t["axpby"].evaluate({"A": c, "B": d}, {"a": 2j, "b": -.5}) - (2j * c - .5 * d)).max() < 1e-12
    assert set(t) == {*want, "axpby"}


def _random_value(depth, r):
    kind = r.choice(["num", "par", "ref", "sum", "conj", "neg", "add", "sub", "mul"] if depth else ["num", "par", "ref"])

    def index(e):
        if not e:
            return r.choice([("var", "i"), ("int", r.randrange(9))])
        return (r.choice(["add", "sub", "mul", "div", "mod"]), index(e - 1), index(e - 1)) if r.random() < .5 else ("neg", index(e - 1))
    if kind == "num":
        return ("num", r.choice([0.0, 1.0, 2.5, 1e-7, 3e20, 0.1]))
    if kind == "par":
        return ("par", "s")
    if kind == "ref":
        return ("ref", "A", tuple(index(2) for _ in range(r.randrange(3))))
    if kind == "sum":
        return ("sum", "k", index(1), _random_value(depth - 1, r))
    if kind in ("conj", "neg"):
        return (kind, _random_value(depth - 1, r))
    return (kind, _random_value(depth - 1, r), _random_value(depth - 1, r))


def test_formulas_survive_writing_and_reading():
    from sansqrit.template_a31 import format_formula, parse_formula
    r = random.Random(1)
    for _ in range(1500):
        tree = ("set", "C", ("i",), _random_value(4, r))
        assert parse_formula(format_formula(tree)) == tree


@pytest.mark.parametrize("text", ["C[i] = A[i", "C[i] = __import__('os')", "C[i] = A[i] ** 2", "C[i] = A[i] / 2", "C[i] = A[i] @ B[i]", "C[i,i] = A[i]", "C[i] = lambda: 1", "C[i] = A.x", "C[1] = 2", "C[i] = 1e999",
                                  "C[i] = " + "(" * 60 + "1" + ")" * 60, "C[i] = é", "", "C[i] = A[1.5]", "C[i] = A[i] B[i]"])
def test_text_that_is_no_formula_is_refused(text):
    from sansqrit.template_a31 import parse_formula
    with pytest.raises((ValidationError, ResourceLimitExceeded)):
        parse_formula(text)


def test_plans_are_reused_only_for_their_own_template():
    from sansqrit.template_a31 import Template, TemplatePlan, registry
    t = registry()["matmul"]
    a, b = z(6, 6) * (rng.random((6, 6)) < .4), z(6, 6) * (rng.random((6, 6)) < .4)
    where = [(0, 0), (5, 2), (3, 3)]
    plan = t.plan({"A": a.shape, "B": b.shape}, where, patterns={"A": a != 0, "B": b != 0})
    for _ in range(3):
        a2, b2 = a * rng.normal(size=a.shape), b * rng.normal(size=b.shape)
        assert np.abs(plan.evaluate(t, {"A": a2, "B": b2}) - [(a2 @ b2)[p] for p in where]).max() < 1e-12
    again = TemplatePlan.from_bytes(plan.to_bytes(), t)
    assert np.array_equal(again.evaluate(t, {"A": a, "B": b}), plan.evaluate(t, {"A": a, "B": b}))
    record = t.to_dict()
    newer, other = Template.from_dict({**record, "version": "2.0"}), Template.from_dict({**record, "formula": "C[i,j] = sum(k<n; 2*A[i,k]*B[k,j])"})
    for wrong in (newer, other):
        with pytest.raises((ValidationError, VerificationError)):
            plan.evaluate(wrong, {"A": a, "B": b})
        with pytest.raises((ValidationError, VerificationError)):
            TemplatePlan.from_bytes(plan.to_bytes(), wrong)
    with pytest.raises((ValidationError, VerificationError)):  # an entry outside the pattern
        plan.evaluate(t, {"A": np.ones((6, 6)), "B": b})
    raw = plan.to_bytes()
    for k in range(0, len(raw), max(1, len(raw) // 40)):
        bad = raw[:k] + bytes([raw[k] ^ 1]) + raw[k + 1:]
        with pytest.raises((ValidationError, VerificationError, ResourceLimitExceeded)):
            TemplatePlan.from_bytes(bad, t)


def test_expansion_stops_at_its_limits_and_on_request():
    from sansqrit.template_a31 import registry
    t = registry()["matmul"]
    big = {"A": (400, 400), "B": (400, 400)}
    with pytest.raises(ResourceLimitExceeded):
        t.plan(big, max_terms=1000)
    with pytest.raises(ResourceLimitExceeded):
        t.plan({"A": (40, 40), "B": (40, 40)}, max_bytes=10_000)
    with pytest.raises(ResourceLimitExceeded):
        t.plan({"A": (200, 200), "B": (200, 200)}, seconds=1e-9)
    stop = threading.Event()
    stop.set()
    start = time.perf_counter()
    with pytest.raises(Exception, match="(?i)cancel|stop") as e:
        t.plan({"A": (200, 200), "B": (200, 200)}, cancel=stop)
    assert not isinstance(e.value, (KeyError, TypeError)) and time.perf_counter() - start < 5


def test_the_registry_is_read_only_and_checked():
    from sansqrit.template_a31 import TemplateRegistry, registry
    r = registry()
    with pytest.raises(ValidationError):
        r.extra = 1
    with pytest.raises(TypeError):
        r["matmul"] = None
    copy = TemplateRegistry.from_json(r.to_json())
    assert copy.digest == r.digest and list(copy) == list(r)
    d = json.loads(r.to_json())
    d["templates"][0]["formula"] = "C[i,j] = sum(k<n; A[i,k]*B[k,j]*2)"
    with pytest.raises(VerificationError):
        TemplateRegistry.from_json(json.dumps(d))
    d = json.loads(r.to_json())
    d["templates"][0]["surprise"] = 1
    with pytest.raises(ValidationError):
        TemplateRegistry.from_json(json.dumps(d))
    with pytest.raises(ValidationError):
        TemplateRegistry.from_json(base64.b64encode(b"x" * 20).decode())


# ------------------------------------------------------------------ expressions
def test_equal_expressions_are_one_object():
    from sansqrit.expression_a31 import ExpressionGraph
    g = ExpressionGraph()
    a, b, c = (g.matrix(m) for m in (z(4, 4), z(4, 4), z(2, 2)))
    assert a @ b + 2 * (a @ b) is 3 * (a @ b) and (a + b) - b is a and (a @ b).H is b.H @ a.H and g.kron(c, a @ g.identity(4)) is g.kron(c, a)
    with pytest.raises(ValidationError):
        a @ ExpressionGraph().matrix(np.eye(4))


def test_random_expressions_and_circuits_have_the_right_rows():
    from sansqrit.expression_a31 import ExpressionGraph
    g = ExpressionGraph()
    A, B, C = z(4, 4), z(4, 4), z(2, 2)
    a, b, c = map(g.matrix, (A, B, C))
    r = np.random.default_rng(2)

    def make(d):
        if not d:
            return [(a, A), (b, B), (g.identity(4), np.eye(4))][r.integers(3)]
        (x, X), (y, Y) = make(d - 1), make(d - 1)
        f = complex(*r.normal(size=2))
        return [(x @ y, X @ Y), (x + y, X + Y), (f * x, f * X), (x.H, X.conj().T), (x - y, X - Y)][r.integers(5)]
    for _ in range(80):
        e, want = make(3)
        k, full = g.kron(e, c), np.kron(want, C)
        scale = max(1, np.abs(full).max())
        assert np.abs(g.dense(k) - full).max() < 1e-12 * scale
        row = int(r.integers(8))
        assert np.abs(np.array([g.row(k, row).get(q, 0) for q in range(8)]) - full[row]).max() < 1e-12 * scale
        assert abs(g.entry(k, row, 3) - full[row, 3]) < 1e-12 * scale
    for s in range(8):
        r = np.random.default_rng(s)
        n, q = int(r.integers(3, 6)), None
        q = CircuitIR(n, global_phase=.3)
        for _ in range(12):
            x = list(INSTRUCTION_SET)[r.integers(len(INSTRUCTION_SET))]
            k, p = INSTRUCTION_SET[x]
            q.append(x, r.permutation(n)[:k or 3].tolist(), r.uniform(-3, 3, p).tolist())
        h = ExpressionGraph()
        assert np.abs(h.dense(h.circuit(q)) - q.unitary_matrix()).max() < 1e-12


def test_sharing_saves_work_and_limits_hold():
    from sansqrit.expression_a31 import ExpressionGraph, sharing_study
    for r in sharing_study():
        assert r["norm"] == pytest.approx(1) and r["warm_terms"] < r["cold_terms"] and r["nodes"] < 60 * r["gates"]
        assert r["largest_difference"] is None or r["largest_difference"] < 1e-12
    g = ExpressionGraph(max_terms=50)
    m = g.matrix(np.ones((16, 16)))
    with pytest.raises(ResourceLimitExceeded):
        g.row(m @ m @ m, 0)
    small = ExpressionGraph(max_nodes=3)
    with pytest.raises(ResourceLimitExceeded):
        for k in range(5):
            small.matrix(np.full((2, 2), k + 1.0))
    with pytest.raises(ResourceLimitExceeded):
        g.dense(g.gate(100, np.eye(2)[::-1], [5]))


# ------------------------------------------------------------------ tables, codecs, plans
def test_a_table_is_used_only_when_it_is_faster():
    from sansqrit.scalars_a31 import ScalarTable, scalar_study

    def slow(a, b):
        time.sleep(.002)
        return a * b
    left, right = np.exp(1j * np.arange(4)), np.arange(5.0)
    t = ScalarTable(slow, left, right, size=1000, uses=1000)
    assert t.enabled and t.report()["entries"] == 20
    i, j = np.array([0, 3, 2]), np.array([4, 0, 1])
    assert np.array_equal(t.apply(i, j), left[i] * right[j])
    never = ScalarTable(lambda a, b: a, left, right, size=1000, uses=1, margin=1e6)
    assert not never.enabled and np.array_equal(never.apply(i, j), left[i])
    with pytest.raises(ValidationError):
        t.apply([4], [0])
    with pytest.raises(ResourceLimitExceeded):
        ScalarTable(np.multiply, np.ones(1000), np.ones(1000))
    rows = scalar_study(sizes=(100, 10_000))
    assert rows and all(r["same_values"] for r in rows)


def test_zfp_gives_back_every_bit():
    from sansqrit import scalars_a31 as s
    try:
        s._zfpy()
    except FeatureNotAvailableError as exc:
        assert "pip install" in str(exc)
        pytest.skip("zfpy is not installed here")
    arrays = [np.array([-0.0, np.nan, np.inf, -np.inf, 5e-324, 1.7e308, 1.0]), z(5, 3, 2), z(3, 3).astype(np.complex64), rng.normal(size=(2, 3, 4, 5)).astype(np.float32)]
    for a in arrays:
        data = s.zfp_pack(a)
        b = s.zfp_unpack(data)
        assert b.tobytes() == a.tobytes() and b.dtype == a.dtype and b.shape == a.shape
        for k in range(0, len(data), max(1, len(data) // 25)):
            with pytest.raises((ValidationError, VerificationError, ResourceLimitExceeded)):
                s.zfp_unpack(data[:k] + bytes([data[k] ^ 4]) + data[k + 1:])
    rows = s.zfp_study()
    assert len({r["family"] for r in rows}) >= 4 and all(r["same_bits"] for r in rows)


def test_a_fixed_factor_gives_the_same_numbers_as_the_plan():
    import scipy.sparse as sp

    from sansqrit.product_a27 import ProductPlan
    a, b = (sp.random(60, 60, density=.08, random_state=np.random.default_rng(k), format="csr") for k in (1, 2))
    a.sort_indices()
    b.sort_indices()
    p = ProductPlan(a, b)
    for _ in range(3):
        x, y = z(a.nnz), z(b.nnz)
        want = p.values(x, y)
        assert np.abs(p.with_left(x).values(y) - want).max() < 1e-13 and np.abs(p.with_right(y).values(x) - want).max() < 1e-13
        batch = z(4, b.nnz)
        assert np.abs(p.with_left(x).values(batch) - np.stack([p.values(x, q) for q in batch])).max() < 1e-13
    with pytest.raises(ValidationError):
        p.with_left(x).values(y[:-1])


def test_plans_against_scipy_and_mkl():
    from sansqrit import mkl_a31 as m
    work = {k: v for k, v in m.reuse_workloads().items() if k in {"band of 9, 4096 rows", "random 5 %, 300 rows"}}
    rows = m.reuse_study(work, repeats=3)
    engines = {r["engine"] for r in rows}
    assert {"SciPy", "Sansqrit", "Sansqrit, left fixed"} <= engines
    assert all(r["largest_difference"] < 1e-12 for r in rows)
    try:
        m._library()
    except FeatureNotAvailableError as exc:
        assert "sansqrit[mkl]" in str(exc) and "MKL" not in engines
        return
    assert "MKL" in engines
    a, b = work["random 5 %, 300 rows"]
    with m.MklPlan(a, b) as plan:
        for _ in range(2):
            x, y = z(a.nnz), z(b.nnz)
            p, q = a.copy(), b.copy()
            p.data, q.data = x, y
            assert abs(plan.product(x, y) - p @ q).max() < 1e-12
        with pytest.raises(ValidationError):
            plan.product(x[:-1], y)


# ------------------------------------------------------------------ caches
def test_the_cache_keeps_what_is_worth_most_within_its_bytes():
    from sansqrit.cache_a31 import CostModel, WorkCache, process_bytes, size_of
    model = CostModel.from_json(CostModel(rates={"dear": (0.0, 1.0), "cheap": (0.0, 1e-9)}, lookup=(1e-6, 1e-12)).to_json())
    box = WorkCache(max_bytes=2500, model=model)
    kilo = lambda v: (lambda: np.full(125, float(v)))
    for k in range(2):
        box.get(("dear", k), kilo(k), kind="dear", work=5.0)
    assert len(box) == 2 and box.bytes == 2 * size_of(np.zeros(125)) >= 2000
    assert box.get("cheap", kilo(9), kind="cheap", work=1.0)[0] == 9 and "cheap" not in box  # never pays
    box.get("dearer", kilo(3), kind="dear", work=50.0)
    assert "dearer" in box and len(box) == 2 and box.stats["evicted"] == 1 and box.stats["peak_bytes"] <= 2500
    value = box.get("dearer", kilo(4), kind="dear", work=50.0)
    assert value[0] == 3 and box.stats["hits"] == 1
    with pytest.raises(ValueError):
        value[0] = 7  # results are read-only
    assert model.seconds("unknown", 1.0) is None and process_bytes() > 10 << 20
    for policy in ("recent", "none"):
        other = WorkCache(max_bytes=2500, policy=policy)
        for k in range(4):
            other.get(k, kilo(k))
        assert list(other._items) == ([2, 3] if policy == "recent" else [])
    with pytest.raises(ValidationError):
        WorkCache(policy="magic")


def test_dropping_also_reaches_calculations_that_are_running():
    from sansqrit.cache_a31 import WorkCache
    box = WorkCache(policy="recent")
    box.get("a", lambda: np.ones(3), tags=["order 1"])
    box.get("b", lambda: np.ones(3), tags=["order 2"])
    assert box.drop("order 1") == 1 and "a" not in box and "b" in box
    started, go = threading.Event(), threading.Event()

    def slow():
        started.set()
        go.wait(10)
        return np.zeros(3)
    worker = threading.Thread(target=lambda: box.get("late", slow, tags=["order 1"]))
    worker.start()
    started.wait(10)
    box.drop("order 1")
    go.set()
    worker.join(10)
    assert "late" not in box
    box.clear()
    assert box.bytes == 0 and len(box) == 0


def test_the_cost_model_predicts_sizes_it_has_not_seen():
    from sansqrit.cache_a31 import admission_study
    studies = [admission_study(requests=300) for _ in range(4)]
    assert min(r["median_relative_error"] for r in studies) < 1.0
    runs = studies[0]["runs"]
    assert runs["repeats", "value"]["hits"] > 0 and runs["repeats", "value"]["peak_bytes"] <= 1 << 20
    best = lambda policy: min(r["runs"]["repeats", policy]["seconds"] for r in studies)  # other programs only ever add time
    for _ in range(2):  # measure again if other programs disturbed the first runs; the limit is the same
        if best("value") < 1.05 * best("none"):
            break
        studies += [admission_study(requests=300) for _ in range(4)]
    assert best("value") < 1.05 * best("none")  # on a fast machine the keys can cost as much as the calculations they save


def test_shared_diagrams_forget_after_a_new_order_or_number_type():
    from sansqrit.cache_a31 import SubgraphCache

    def ansatz(x, n=5):
        c = CircuitIR(n)
        for k in range(3):
            for q in range(n):
                c.append("Ry", [q], [float(x[k * n + q])])
            for q in range(n - 1):
                c.cx(q, q + 1)
        return c
    x, g = np.random.default_rng(0).uniform(0, 3, 15), SubgraphCache(5)
    check = lambda: np.abs(g.matrix(ansatz(x)).to_dense() - ansatz(x).unitary_matrix()).max()
    assert check() < 1e-12
    cold = g.stats["gates_multiplied"]
    assert check() < 1e-12 and g.stats["gates_multiplied"] == cold  # nothing is multiplied again
    x[13] += .1
    assert check() < 1e-12
    late = g.stats["gates_multiplied"] - cold
    x[1] += .1
    assert check() < 1e-12
    assert 0 < late < g.stats["gates_multiplied"] - cold - late  # a change near the end keeps the beginning
    before = g.stats["gates_multiplied"]
    g.change(order=[4, 3, 2, 1, 0])
    m = g.matrix(ansatz(x)).to_dense()
    flip = [int(format(k, "05b")[::-1], 2) for k in range(32)]
    assert np.abs(m - ansatz(x).unitary_matrix()[np.ix_(flip, flip)]).max() < 1e-12 and g.stats["gates_multiplied"] > before
    g.change(dtype="complex64")
    single = np.abs(g.matrix(ansatz(x)).to_dense() - m).max()
    assert 1e-12 < single < 1e-5  # calculated again with fewer digits
    with pytest.raises(ValidationError):
        g.change(order=[0, 0, 1, 2, 3])


# ------------------------------------------------------------------ widths and the catalogue
def test_width_table_is_exact_and_can_be_checked_again(tmp_path):
    from sansqrit.widths_a31 import export_widths, reconcile_widths, width_row
    r = width_row(500)
    assert r["entries"] == 4 ** 500 and r["state_bytes"] == 16 << 500 and r["matrix_bytes"] == 16 * 4 ** 500
    with pytest.raises(ValidationError):
        width_row(501)
    try:
        assert export_widths(tmp_path / "w.xlsx") == 500
    except FeatureNotAvailableError as exc:
        assert "sansqrit[data]" in str(exc)
        return
    out = reconcile_widths(tmp_path / "w.xlsx")
    assert not out["different"] and out["widths"] == 500 and out["no_result"] == 3500  # no spreadsheet program has opened it yet
    import openpyxl
    book = openpyxl.load_workbook(tmp_path / "w.xlsx")
    cells = [c for row in book.active.iter_rows() for c in row if isinstance(c.value, str)]
    side = next(c for c in cells if c.value == str(1 << 100))
    formula = next(c for c in cells if c.value.startswith("="))
    right = float(reconcile_widths(tmp_path / "w.xlsx", values={formula.coordinate: 1.5})["different"][0][1].split()[-1])
    assert reconcile_widths(tmp_path / "w.xlsx", values={formula.coordinate: right})["exact"] == 1
    side.value = str((1 << 100) + 1)
    book.save(tmp_path / "bad.xlsx")
    assert reconcile_widths(tmp_path / "bad.xlsx")["different"] == [(side.coordinate, "the exact integer differs")]


def test_the_catalogue_is_counted_not_made():
    import math

    from sansqrit.widths_a31 import catalog_footprint
    r = catalog_footprint((10, 500), check_widths=(3, 4))
    assert r["checked"]["differences"] == 0 and r["checked"]["places_built"] > 500 and r["checked"]["rows_compared"] > 30
    p = {x["gate"]: x for x in r["patterns"]}
    assert set(p) == set(INSTRUCTION_SET)
    assert p["CNOT"]["widths"][500]["places"] == 500 * 499 and p["CZ"]["widths"][500]["places"] == math.comb(500, 2)
    assert p["Toffoli"]["widths"][10]["places"] == 10 * math.comb(9, 2) and p["CNOT"]["widths"][500]["entries_of_one_matrix"] == 1 << 500
    assert r["stored_bytes"] < 10_000 < 10 ** 9 < r["full_catalog_bytes_estimate"][500]
    with pytest.raises(ValidationError):
        catalog_footprint((501,))


# ------------------------------------------------------------------ optional packages
def test_missing_packages_are_named_with_the_command_that_installs_them(monkeypatch):
    from sansqrit import versions_a31 as v
    monkeypatch.setattr(v, "_requirements", lambda: [("qiskit", "qiskit", ">=1.1"), ("data", "pandas", ">=2,<9")])
    have = {}
    monkeypatch.setattr(v, "installed_version", have.get)
    with pytest.raises(FeatureNotAvailableError, match=r"pip install 'sansqrit\[qiskit\]'") as e:
        v.need("qiskit")
    assert e.value.details["packages"] == ["qiskit"]
    have.update(qiskit="1.0.2")
    with pytest.raises(FeatureNotAvailableError, match="1.0.2 does not fit >=1.1"):
        v.need("qiskit")
    newest = [x for x in v.tested_versions()["groups"]["qiskit"]["newest"]["packages"] if x.startswith("qiskit==")][0].split("==")[1]
    for version, state in ((newest, "tested"), ("1.99.0", "not tested with this version")):
        have.update(qiskit=version)
        v.need("qiskit")
        assert v.version_table("qiskit")[0]["state"] == state
    with pytest.raises(ValidationError, match="unknown extras"):
        v.version_table("teleporter")


def test_every_extra_of_the_package_is_in_the_table():
    from sansqrit.versions_a31 import tested_versions, version_table
    rows = version_table()
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert {"qiskit", "cirq", "data"} <= {r["extra"] for r in rows} and all(f"{r['extra']} = [" in text or r["extra"] in text for r in rows)
    for name, group in tested_versions()["groups"].items():
        for test in group["tests"]:
            assert (ROOT / test).exists(), (name, test)


def test_the_smallest_allowed_versions_are_the_ones_that_were_tested():
    """A lower limit in pyproject.toml is a promise, so it has to be a version that CI installs."""
    import re

    from sansqrit.versions_a31 import _fits, _numbers, _plain, tested_versions
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    limits = {(_plain(n), v) for n, v in re.findall(r'"([A-Za-z0-9._-]+)(?:\[[^\]]*\])?>=([0-9.]+)', text)}
    pairs = [x.split("==") for g in tested_versions()["groups"].values() for x in g["oldest"]["packages"]]
    oldest = {_plain(n): min((v for m, v in pairs if m == n), key=_numbers) for n, _ in pairs}
    checked = 0
    for name, low in limits:
        if name in oldest:
            assert _numbers(oldest[name])[:len(_numbers(low))] == _numbers(low), (name, low, oldest[name])
            checked += 1
    assert checked >= 14
    assert _fits("1.10", ">=1.9,<2") and not _fits("2.0", "<2") and _fits("3.4.1", "~=3.3") and not _fits("4.0", "~=3.3") and _fits("9.0", "")


def test_version_tool_reads_the_same_list():
    from sansqrit.versions_a31 import tested_versions
    run = lambda *a: subprocess.run([sys.executable, str(ROOT / "tools/tested_versions.py"), *a], capture_output=True, text=True)
    want = tested_versions()["groups"]["qiskit"]["oldest"]["packages"]
    assert run("packages", "qiskit", "oldest").stdout.split() == want
    assert run("tests", "base").stdout.split() == tested_versions()["groups"]["base"]["tests"]
    assert run("check", "pennylane", "oldest").returncode == 1 and run("packages", "qiskit").returncode == 2
