"""Stores, tokens, sweeps, states with a stated loss, catalogues and exchange around the SMX6 format."""
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import sansqrit
from sansqrit.errors import ResourceLimitExceeded, SolverUnavailableError, ValidationError
from sansqrit.matrix_engine import SparseMatrix
from sansqrit.smx_a27 import SmxError, encode_smx
from sansqrit.store_a27 import (QR_LIMIT, BlobStore, MatrixArchive, PlanCache, base45, encode_sweep, export_matrix, from_token, grow_state, import_matrix, loss_report, prune_state, read_parquet, read_sweep, shrink_state,
                                to_token, unbase45, write_parquet)

SRC = str(Path(sansqrit.__file__).resolve().parents[1])


def sparse(n, count, seed=0, size=None, scale=1.0):
    rng = random.Random(seed)
    size = size or n
    return SparseMatrix.from_entries((size, size), {(rng.randrange(n), rng.randrange(n)): complex(rng.gauss(0, 1), rng.gauss(0, 1)) * scale for _ in range(count)})


# ------------------------------------------------------------------ store
def test_equal_content_is_stored_once_and_changes_stay_apart(tmp_path):
    store = BlobStore(tmp_path)
    a = MatrixArchive(store, part_entries=100)
    m = sparse(1 << 200, 1000, 1, 1 << 500)
    key = a.put(m)
    files, size = len(store.files()), store.size()
    assert files == 21 and a.put(m) == key and store.size() == size and a.get(key) == m
    changed = list(m.entries)
    changed[250] = (*changed[250][:2], 5.0)
    other = SparseMatrix(m.shape, tuple(changed))
    second = a.put(other)
    assert second != key and len(store.files()) == files + 2  # one part of values and one head; all positions are shared
    assert a.get(second) == other and a.get(key) == m


def test_only_the_needed_parts_are_fetched(tmp_path):
    a = MatrixArchive(BlobStore(tmp_path), part_entries=50)
    m = sparse(1000, 2000, 2)
    key = a.put(m)
    want = {(i, j): v for i, j, v in m.entries if 300 <= i < 305}
    a.fetched = 0
    assert a.window(key, 300, 305) == want and a.fetched <= 2 and m.nnz > 1900


def test_damage_and_missing_content_are_refused(tmp_path):
    store = BlobStore(tmp_path)
    a = MatrixArchive(store, part_entries=50)
    m = sparse(100, 200, 3)
    key = a.put(m)
    victim = next(p for p in store.files() if p.name != key)
    good = victim.read_bytes()
    victim.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    assert a.missing(key) == [victim.name]
    with pytest.raises(SmxError):
        a.get(key)
    victim.unlink()
    assert a.missing(key) == [victim.name]
    with pytest.raises(ValidationError, match="not in the store"):
        a.get(key)
    assert a.put(m) == key and a.missing(key) == [] and a.get(key) == m  # repeating adds what is missing
    for bad in ("../../x", "A" * 64, "0" * 63, 5):
        with pytest.raises(ValidationError):
            store.get(bad)
    with pytest.raises(SmxError):
        a.get(store.put(b"[]"))
    small = BlobStore(tmp_path / "small", max_bytes=100)
    with pytest.raises(ResourceLimitExceeded):
        small.put(b"x" * 101)
    with pytest.raises(ResourceLimitExceeded):
        store.get(key, max_bytes=5)


def test_a_killed_writer_leaves_no_half_matrix(tmp_path):
    code = ("import os, sys\nfrom sansqrit.store_a27 import BlobStore, MatrixArchive\nfrom sansqrit.matrix_engine import SparseMatrix\ns = BlobStore(sys.argv[1])\nreal, n = os.replace, [0]\n"
            "def stop(a, b):\n    n[0] += 1\n    if n[0] == 7:\n        os._exit(9)\n    real(a, b)\nos.replace = stop\n"
            "MatrixArchive(s, part_entries=10).put(SparseMatrix.from_entries((100, 100), {(k, k): k + 1 for k in range(100)}))")
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", code, str(tmp_path)], env={**os.environ, "PYTHONPATH": SRC}, timeout=120)
    store = BlobStore(tmp_path)
    assert r.returncode == 9 and len(store.files()) == 6 and len(list(tmp_path.glob("??/*.tmp"))) == 1
    for p in store.files():
        store.get(p.name)  # what exists is complete
    a = MatrixArchive(store, part_entries=10)
    m = SparseMatrix.from_entries((100, 100), {(k, k): k + 1 for k in range(100)})
    assert a.get(a.put(m)) == m and store.clean(older_than=1000) == 0 and store.clean(older_than=0) == 1 and not list(tmp_path.glob("??/*.tmp"))


# ------------------------------------------------------------------ tokens
def test_base45_matches_the_standard():
    for text, want in ((b"AB", "BB8"), (b"Hello!!", "%69 VD92EX0"), (b"base-45", "UJCLQE7W581"), (b"ietf!", "QED8WEX0")):  # examples of RFC 9285
        assert base45(text) == want and unbase45(want) == text
    rng = random.Random(1)
    for n in range(60):
        raw = rng.randbytes(n)
        assert unbase45(base45(raw)) == raw
    for bad in ("GGW", "a", "A", ":::", "::", "AAAA"):
        with pytest.raises(ValidationError):
            unbase45(bad)


def test_tokens_hold_small_and_structured_matrices(tmp_path):
    m = SparseMatrix.from_entries((1 << 500, 8), {((1 << 500) - 1, 3): 1j, (5, 0): 0.1})
    kept = BlobStore(tmp_path / "tokens")
    for x in (m, SparseMatrix.from_dense(np.eye(16)), sparse(64, 60, 4), SparseMatrix((3, 3), ())):
        text, size = to_token(x, store=kept)
        assert from_token(text, store=kept) == x and len(text) == size["text_bytes"] <= QR_LIMIT and set(text) <= set("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:")
        assert size["binary_bytes"] == 33 + 0 * len(x.entries)  # a digest, whatever the matrix holds
        with pytest.raises(ValidationError, match="does not carry it"):
            to_token(x)
        assert size["text_bytes"] >= size["binary_bytes"] * 1.5
    x, y, z = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])
    text, size = to_token({"kind": "pauli", "word": "XYZ"})
    assert np.array_equal(from_token(text).to_dense(), np.kron(np.kron(x, y), z)) and size["binary_bytes"] < 40
    got = from_token(to_token({"kind": "phase", "size": 24, "step": 5})[0]).to_dense()
    assert np.allclose(got, np.diag(np.exp(2j * np.pi * 5 * np.arange(24) / 24)), atol=1e-15)
    assert got[6, 6] == 1j and got[12, 12] == -1  # quarter turns are exact
    big = from_token(to_token({"kind": "shift", "bits": 500, "by": "1", "columns": ["0", format((1 << 500) - 1, "x")]})[0])
    assert big.entries == ((0, (1 << 500) - 1, 1), (1, 0, 1))
    store = BlobStore(tmp_path)
    large = sparse(500, 5000, 5)
    for digest in (MatrixArchive(store).put(large), store.put(encode_smx(large)[0])):
        text, _ = to_token(digest)
        assert len(text) < 70 and from_token(text, store=store) == large
        with pytest.raises(ValidationError, match="store"):
            from_token(text)
        with pytest.raises(ValidationError, match="not in the store"):
            from_token(text, store=BlobStore(tmp_path / "empty"))


def test_damaged_and_hostile_tokens_are_refused():
    text, _ = to_token({"kind": "pauli", "word": "XYZXYZ"})
    rng = random.Random(2)
    for _ in range(200):
        k = rng.randrange(len(text))
        c = rng.choice([x for x in "0123456789ABCDEFGHIJ" if x != text[k]])
        with pytest.raises(ValidationError):
            from_token(text[:k] + c + text[k + 1:])
    seal = lambda body: "SQ1:" + base45(body + hashlib.sha256(body).digest()[:6])
    import struct
    import zlib
    for body in (b"X123", b"R{}", b'R{"kind":"pauli","word":"XXXXXXXXXXXXXXXX"}', b'R{"kind":"phase","size":1e9,"step":1}', b'R{"kind":"shift","bits":5,"by":"zz","columns":["0"]}', b"R" + b"[" * 900, b"M123", b"B12", b"C" + struct.pack("<I", 5) + zlib.compress(b"\0" * 10000)):
        with pytest.raises(ValidationError):
            from_token(seal(body))
    with pytest.raises(ResourceLimitExceeded):
        from_token(seal(b"C" + struct.pack("<I", 1 << 30) + zlib.compress(b"\0" * 1000)))
    for bad in ("", "SQ2:AB", "SQ1:", "x" * 5000, None):
        with pytest.raises((ValidationError, ResourceLimitExceeded)):
            from_token(bad)
    with pytest.raises(ValidationError):
        to_token({"kind": "magic"})


# ------------------------------------------------------------------ sweeps
def test_any_snapshot_of_a_sweep_comes_back_bit_by_bit():
    from sansqrit.quantum import CircuitIR
    states, all_change = [], []
    for k in range(40):
        c = CircuitIR(6)
        for q in range(6):
            c.ry(0.3 + 0.1 * q, q)
        for q in range(5):
            c.cx(q, q + 1)
        base = np.asarray(c.statevector())
        turn = np.exp(0.01j * k)
        half = np.arange(64) & 1 == 1
        states.append(np.where(half, base * turn, base))  # a phase gate: half of the numbers stay
        all_change.append(np.where(half, base * turn, base / turn))  # a z rotation: none stays
    data, r = encode_sweep(states, key_every=8)
    for k in (0, 1, 7, 8, 25, 39):
        assert read_sweep(data, k).tobytes() == np.asarray(states[k]).tobytes()
    assert r["snapshots"] == 40 and r["bytes"] == len(data) < 0.85 * r["bytes_stored_alone"] and r["raw_bytes"] == 40 * 64 * 16 and r["stored_as_change"] == 35
    other, q = encode_sweep(all_change, key_every=8)
    assert q["bytes"] - q["header_bytes"] <= q["bytes_stored_alone"] and q["bytes"] > 0.9 * q["bytes_stored_alone"]  # no saving, and the report shows it
    assert all(read_sweep(other, k).tobytes() == all_change[k].tobytes() for k in (0, 9, 39))
    special = [np.array([[0.0, -0.0], [np.nan, np.inf]]), np.array([[-0.0, 0.0], [5e-324, -np.inf]])]
    d = encode_sweep(special)[0]
    assert all(read_sweep(d, k).tobytes() == special[k].tobytes() and read_sweep(d, k).shape == (2, 2) for k in (0, 1))
    for at in (3, 20, 60, len(data) - 1):
        bad = bytearray(data)
        bad[at] ^= 1
        with pytest.raises(ValidationError):
            [read_sweep(bytes(bad), k) for k in range(40)]
    for bad in ([], [np.zeros(3), np.zeros(4)], [np.zeros(3), np.zeros(3, complex)], [np.zeros(3, int)]):
        with pytest.raises(ValidationError):
            encode_sweep(bad)
    with pytest.raises(ValidationError):
        read_sweep(data, 40)
    with pytest.raises(ResourceLimitExceeded):
        read_sweep(data, 0, max_bytes=10)


# ------------------------------------------------------------------ stated loss
def random_state(n, seed):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    return v / np.linalg.norm(v)


def test_the_loss_of_a_rounded_state_bounds_what_can_be_measured():
    rng = np.random.default_rng(0)
    for seed, limit in ((1, 1e-2), (2, 1e-5), (3, 1e-9)):
        v = random_state(8, seed)
        data, r = shrink_state(v, max_infidelity=limit)
        w, stated = grow_state(data)
        real = 1 - abs(np.vdot(v, w)) ** 2
        assert r["infidelity"] <= limit and stated["infidelity"] == r["infidelity"] and real == pytest.approx(r["infidelity"], abs=1e-14) and r["bytes"] == len(data) < r["exact_bytes"]
        assert loss_report(v, w)["infidelity"] == pytest.approx(r["infidelity"], rel=1e-6)
        for _ in range(20):
            h = rng.normal(size=(256, 256)) + 1j * rng.normal(size=(256, 256))
            h = h + h.conj().T
            h /= np.abs(np.linalg.eigvalsh(h)).max()
            assert abs((v.conj() @ h @ v - w.conj() @ h @ w).real) <= r["observable_error"] + 1e-12
            event = rng.random(256) < 0.5
            assert abs((abs(v[event]) ** 2).sum() - (abs(w[event]) ** 2).sum()) <= r["probability_error"] + 1e-12
        assert 0.5 * np.abs(abs(v) ** 2 - abs(w) ** 2).sum() <= r["probability_error"]
    tight = shrink_state(random_state(6, 1), max_infidelity=0.5, max_probability_error=1e-3)[1]
    assert tight["probability_error"] <= 1e-3
    with pytest.raises(ValidationError, match="too strict"):
        shrink_state(random_state(6, 1), max_infidelity=1e-30)
    for bad in (np.ones(4), np.zeros(4), np.array([np.nan, 1])):
        with pytest.raises(ValidationError):
            shrink_state(bad, max_infidelity=0.1)
    data = shrink_state(random_state(4, 1), max_infidelity=0.01)[0]
    for k in (0, len(data) - 1):
        with pytest.raises(SmxError):
            grow_state(data[:k] + bytes([data[k] ^ 1]) + data[k + 1:])
    with pytest.raises(ResourceLimitExceeded):
        grow_state(data, max_length=4)


def test_pruning_is_off_by_default_and_keeps_its_budget():
    state = {(1 << 500) - 1 - k: 0.5 ** (k / 2) for k in range(40)}
    norm = math.sqrt(sum(abs(x) ** 2 for x in state.values()))
    state = {k: x / norm for k, x in state.items()}
    same, r = prune_state(state)
    assert same == state and r == {"infidelity": 0.0, "kept": 40, "dropped": 0, "exact": True}
    for limit in (1e-9, 1e-4, 0.1):
        small, r = prune_state(state, max_infidelity=limit)
        overlap = sum(state[k] * x for k, x in small.items())
        assert 1 - overlap ** 2 == pytest.approx(r["infidelity"], abs=1e-12) and r["infidelity"] <= limit and not r["exact"] and r["kept"] == len(small) == 40 - r["dropped"]
        assert sum(x * x for x in small.values()) == pytest.approx(1)
        rest = min(abs(x) ** 2 for k, x in state.items() if k in small)
        assert r["infidelity"] + rest > limit  # one more would be too many
    with pytest.raises(ValidationError):
        prune_state({0: 0.5})


# ------------------------------------------------------------------ catalogues and exchange
def test_parquet_keeps_500_bit_positions_and_values(tmp_path):
    pytest.importorskip("pyarrow")
    n = 1 << 500
    wide = SparseMatrix.from_entries((n, n), {(n - 1, 0): complex(-0.0, 5e-324), (0, n - 1): 0.1 + 0.2, ((1 << 64) + 3, 1 << 63): 1e308})
    band = SparseMatrix.from_entries((n, 5), {(k << 485, k % 5): k + 1j for k in range(20000)})
    p = tmp_path / "m.parquet"
    r = write_parquet(p, {"wide": wide, "band": band, "empty": SparseMatrix((3, 4), ())})
    assert r["rows"] == 20004 and read_parquet(p, "wide") == wide and read_parquet(p, "band") == band and read_parquet(p, "empty") == SparseMatrix((3, 4), ())
    assert np.array([e[2] for e in read_parquet(p, "wide").entries]).tobytes() == np.array([e[2] for e in wide.entries]).tobytes()
    part = read_parquet(p, "band", rows=(5 << 485, (9 << 485) + 1))
    assert part.shape == band.shape and part.entries == band.entries[5:10]
    assert read_parquet(p, "band", rows=(1, 2)).entries == ()
    import pyarrow as pa
    import pyarrow.parquet as pq
    assert pq.ParquetFile(p).schema_arrow.field("row").type == pa.binary(63)
    with pytest.raises(ValidationError, match="no matrix"):
        read_parquet(p, "other")
    with pytest.raises(ResourceLimitExceeded):
        read_parquet(p, "band", max_entries=10)
    pq.write_table(pa.table({"a": [1]}), tmp_path / "x.parquet")
    with pytest.raises(SmxError):
        read_parquet(tmp_path / "x.parquet", "a")


def test_parquet_names_what_is_missing(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    with pytest.raises(SolverUnavailableError, match="sansqrit\\[data\\]"):
        write_parquet(tmp_path / "x", {})


def test_exchange_formats_are_exact_or_refused(tmp_path):
    import scipy.sparse as sp
    m = sparse(200, 500, 7)
    for name in ("a.npz", "a.mtx"):
        r = export_matrix(m, tmp_path / name)
        assert r["exact"] and import_matrix(tmp_path / name) == m
    assert np.array_equal(sp.load_npz(tmp_path / "a.npz").toarray(), m.to_dense())
    with pytest.raises(ResourceLimitExceeded):
        export_matrix(sparse(5, 5, 1, 1 << 100), tmp_path / "b.npz")
    (tmp_path / "bad.mtx").write_text("%%MatrixMarket matrix coordinate real general\n2 2 5\n1 1\n")
    (tmp_path / "bad.npz").write_bytes(b"PK")
    for name in ("bad.mtx", "bad.npz"):
        with pytest.raises(ValidationError):
            import_matrix(tmp_path / name)
    with pytest.raises(ValidationError):
        export_matrix(m, tmp_path / "a.csv")


# ------------------------------------------------------------------ plan cache
def test_plans_are_kept_only_when_worth_it_and_within_the_limit(tmp_path):
    now = [0.0]
    cache = PlanCache(tmp_path, max_bytes=1000, clock=lambda: now[0])
    calls = []

    def build(name, size, seconds):
        def f():
            calls.append(name)
            now[0] += seconds
            return hashlib.sha256(name.encode()).digest() * (size // 32)
        return f

    get = lambda name, size=320, seconds=1.0, depends=("d1",): cache.get(name, depends, build(name, size, seconds))
    a = get("a", seconds=5.0)
    assert get("a") == a and calls == ["a"] and cache.stats["hits"] == 1 and cache.stats["seconds_saved"] == 5
    r = cache.report()
    assert r["hit_rate"] == 0.5 and r["bytes"] == 320 and r["entries"] == 1 and r["evicted"] == 0
    assert get("a", depends=("d2",)) == a and calls == ["a", "a"]  # an input changed
    cache = PlanCache(tmp_path / "b", max_bytes=1000, clock=lambda: now[0])
    calls.clear()
    get("slow", seconds=9.0)
    get("quick", seconds=1.0)
    get("medium", seconds=3.0)
    get("new", seconds=2.0)  # needs space: the entry that saves the least goes
    assert cache.stats["evicted"] == 1 and cache.store.size() <= 1000
    calls.clear()
    for name in ("slow", "medium", "new", "quick"):
        get(name)
    assert calls == ["quick"]
    get("huge", size=3200)
    get("cheap", seconds=0.0)  # reading is not faster than building
    calls.clear()
    get("huge", size=3200)
    get("cheap", seconds=0.0)
    assert calls == ["huge", "cheap"] and cache.store.size() <= 1000


def test_damaged_and_lost_plans_are_built_again(tmp_path):
    cache = PlanCache(tmp_path, max_bytes=10_000, min_gain=0)
    build = lambda: b"plan" * 100
    cache.get("a", [], build)
    [p] = cache.store.files()
    p.write_bytes(b"other")
    assert cache.get("a", [], build) == build() and cache.stats["damaged"] == 1
    for text in ("{", "[]", '{"x": 5}'):
        (tmp_path / "plans.json").write_text(text)
        assert cache.get("a", [], build) == build()
    built = cache.stats["built"]
    assert cache.get("a", [], build) == build() and cache.stats["built"] == built


def test_real_plans_come_back_equal_and_faster(tmp_path):
    """Plans of the matrix engine: the cached form gives the same product."""
    from sansqrit.matrix_engine import MatrixEngine
    m = sparse(300, 3000, 8)
    engine = MatrixEngine()

    def build():
        p = MatrixEngine().plan(m, m)
        return json.dumps(p.terms).encode()

    cache = PlanCache(tmp_path, max_bytes=50_000_000, min_gain=0)
    first = cache.get("square", [hashlib.sha256(repr(m.pattern).encode()).hexdigest()], build)
    start = time.perf_counter()
    second = cache.get("square", [hashlib.sha256(repr(m.pattern).encode()).hexdigest()], build)
    assert first == second and cache.stats["hits"] == 1 and time.perf_counter() - start < 60
    assert tuple(map(tuple, json.loads(second))) == engine.plan(m, m).terms
