"""Every binary reader of the package gets forged input whose checksums are recomputed, and compressed bombs.

A reader may refuse (with an error of this package) or return something valid. It may not crash, hang or allocate without limit.
"""
import base64
import gzip
import hashlib
import json
import random
import sqlite3
import struct
import threading
import time
import tracemalloc
import zlib
from contextlib import closing

import numpy as np
import pytest

from sansqrit import matrix_codec, matrix_engine
from sansqrit.cluster import WorkerClient, _ThreadedWorker, decode_compressed_payload, encode_compressed_payload
from sansqrit.errors import QuantumError, ResourceLimitExceeded, ValidationError, VerificationError
from sansqrit.jobs.store import ArtifactStore
from sansqrit.matrix_a10 import decode_expression, encode_expression
from sansqrit.matrix_a20 import SparseChunkStore, decode_row, encode_row
from sansqrit.matrix_engine import FormulaStore, MatrixEngine, MatrixStore, SparseMatrix
from sansqrit.security import gunzip
from sansqrit.smx_a27 import SmxFile, encode_smx
from sansqrit.store_a27 import PlanCache, encode_sweep, from_token, grow_state, read_sweep, shrink_state, to_token, unbase45, base45
from sansqrit.weighted_dd import decode_dd, encode_dd

SMALL = SparseMatrix.from_entries((16, 16), {(k, (3 * k) % 16): complex(k + 1, k % 3) for k in range(16)})
sha = lambda b: hashlib.sha256(b).digest()


def _dd():
    from sansqrit.weighted_dd import DDManager
    m = DDManager()
    return encode_dd(m.from_sparse(SMALL)) if hasattr(m, "from_sparse") else None


def _expression():
    from sansqrit.matrix_a9 import identity, matrix
    from sansqrit.matrix_a10 import parameter
    from sansqrit.matrix_a9 import kron
    return encode_expression(kron(matrix(np.eye(2)), kron(parameter("a", (2, 2)), identity(4))))


def _smx():
    data = encode_smx(SMALL, layout="coo", codec="raw")[0]
    n = 40 + struct.unpack("<I", data[4:8])[0]
    head, body = json.loads(data[40:n]), data[n:]

    def seal(b):
        h = json.loads(json.dumps(head))
        for p in h["parts"]:
            p["sha256"] = hashlib.sha256(b[p["offset"]:p["offset"] + sum(p["packed"])]).hexdigest()
        raw = json.dumps(h).encode()
        return b"SMX6" + struct.pack("<I", len(raw)) + sha(raw) + raw + b

    return body, seal, lambda b: SmxFile(b).read()


def _sweep():
    data = encode_sweep([np.arange(4.0), np.arange(4.0) + 1])[0]
    n = struct.unpack("<I", data[4:8])[0]
    return data[40:40 + n], lambda h: b"SWP1" + struct.pack("<I", len(h)) + sha(h) + h + data[40 + n:], lambda b: [read_sweep(b, k) for k in (0, 1)]


def _token():
    body = unbase45(to_token({"kind": "pauli", "word": "XZ"})[0][4:])[:-6]
    return body, lambda b: "SQ1:" + base45(b + sha(b)[:6]), from_token


def _rounded():
    v = np.arange(1, 9) / np.linalg.norm(np.arange(1, 9))
    data = shrink_state(v, max_infidelity=1e-3)[0]
    n = 8 + struct.unpack("<I", data[4:8])[0]
    h = json.loads(data[8:n])

    def seal(b):
        head = json.dumps({**h, "sha256": hashlib.sha256(b).hexdigest()}).encode()
        return b"LSY1" + struct.pack("<I", len(head)) + head + b

    return data[n:], seal, grow_state


READERS = {
    "sqmx-1": lambda: (matrix_engine.encode_matrix(SMALL), bytes, matrix_engine.decode_matrix),
    "SMX5": lambda: (matrix_codec.encode_matrix(SMALL)[32:], lambda b: sha(b) + b, matrix_codec.decode_matrix),
    "SQR1": lambda: (encode_row([1, 5, 9], [1, 2j, 1], coordinate_bits=20), bytes, decode_row),
    "SDD6": lambda: (_dd()[32:], lambda b: sha(b) + b, decode_dd),
    "expression": lambda: (_expression(), bytes, decode_expression),
    "SMX6": _smx,
    "SWP1": _sweep,
    "LSY1": _rounded,
    "token": _token,
    "cluster message": lambda: (gzip.compress(b'{"cmd":"ping"}'), lambda b: {"cmd": "compressed", "codec": "gzip+base64", "payload": base64.b64encode(b).decode()}, decode_compressed_payload),
}
PACKAGE = (QuantumError, ValidationError, ResourceLimitExceeded, VerificationError)


@pytest.mark.parametrize("name", READERS)
def test_forged_input_is_refused_or_read_but_never_crashes(name):
    body, seal, read = READERS[name]()
    read(seal(body))  # the untouched input is valid
    rng = random.Random(name)
    allowed = PACKAGE + ((ValueError,) if name == "cluster message" else ())  # the worker reports any error as text
    refused = 0
    tracemalloc.start()
    start = time.monotonic()
    try:
        for k in range(400):
            b = bytearray(body)
            kind = k % 4
            if kind == 0:
                b[rng.randrange(len(b))] ^= 1 << rng.randrange(8)
            elif kind == 1:
                b = b[:rng.randrange(len(b))]
            elif kind == 2:
                at = rng.randrange(len(b))
                b[at:at + rng.randrange(1, 9)] = rng.choice([b"\xff" * 8, b"99999999", b"-1", b"null", b"[]", b"\0" * 8, b"1e999", b'"'])
            else:
                b += rng.randbytes(rng.randrange(1, 9))
            try:
                read(seal(bytes(b)))
            except allowed:
                refused += 1
        for bad in (b"", b"[" * 200_000, b"{" * 10, b"null", b"[]", b"\0" * 100):
            with pytest.raises(allowed + ((RecursionError,) if name == "cluster message" else ())):
                read(seal(bad))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert refused > 100 and peak < 60e6 and time.monotonic() - start < 60


def test_bombs_do_not_expand():
    bomb = gzip.compress(b"0" * (300 << 20), 9)
    raw = zlib.compress(b"\0" * (300 << 20), 9)
    assert len(bomb) < 400_000
    tracemalloc.start()
    try:
        with pytest.raises(ResourceLimitExceeded):
            gunzip(bomb, 1 << 20)
        with pytest.raises(ResourceLimitExceeded):
            decode_compressed_payload({"cmd": "compressed", "codec": "gzip+base64", "payload": base64.b64encode(bomb).decode()}, max_bytes=1 << 20)
        head = json.dumps({"dictionary": 0, "id_width": 16, "nnz": 3, "shape": ["4", "4"], "version": 1}).encode()
        forged = b"SMX5" + struct.pack(">I", len(head)) + head + raw
        with pytest.raises(ValidationError):
            matrix_codec.decode_matrix(sha(forged) + forged)
        good = _dd()[32:]
        forged = good[:struct.calcsize(">4sHII dd")] + raw
        with pytest.raises(ValidationError):
            decode_dd(sha(forged) + forged)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 20e6
    for bad in (bomb[:100], b"", b"abc", gzip.compress(b"a") + b"x"):
        with pytest.raises(ValidationError):
            gunzip(bad, 1 << 30)
    assert gunzip(gzip.compress(b"abc"), 3) == b"abc"


def test_a_worker_refuses_a_bomb_and_keeps_working(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    w = _ThreadedWorker("127.0.0.1", 0, max_payload=1 << 20)
    t = threading.Thread(target=w.serve_forever, daemon=True)
    t.start()
    try:
        c = WorkerClient(*w.server_address)
        bomb = gzip.compress(b" " * (50 << 20))
        with pytest.raises(QuantumError, match="unpacks to more"):
            c.request({"cmd": "compressed", "codec": "gzip+base64", "payload": base64.b64encode(bomb).decode()})
        (tmp_path / "big.json.gz").write_bytes(bomb)
        with pytest.raises(QuantumError, match="unpacks to more"):
            c.request({"cmd": "restore", "path": "big.json.gz"})
        assert c.request({"cmd": "ping"})["ok"]
        packed = WorkerClient(*w.server_address, compression=True)
        assert packed.request({"cmd": "set_state", "n_qubits": 2, "state": {"3": [1.0, 0.0]}})["nnz"] == 1
        saved = packed.request({"cmd": "checkpoint", "path": "ok.json.gz"})
        packed.request({"cmd": "clear"})
        assert packed.request({"cmd": "restore", "path": saved["path"]})["nnz"] == 1 and packed.request({"cmd": "get_state"})["state"] == {"3": [1.0, 0.0]}
        monkeypatch.setattr("sansqrit.cluster._unpacked_limit", lambda m=None: 10)
        with pytest.raises(QuantumError, match="response"):
            c.request({"cmd": "get_state"})
    finally:
        w.shutdown()
        monkeypatch.undo()
    assert decode_compressed_payload(encode_compressed_payload({"cmd": "x"})) == {"cmd": "x"}


def test_stored_artifacts_and_databases_are_checked(tmp_path):
    a = ArtifactStore(tmp_path / "a")
    key = a.put_bytes(b"content" * 100)
    assert a.get_bytes(key) == b"content" * 100
    with pytest.raises(VerificationError):
        a._path(key).write_bytes(gzip.compress(b"other"))
        a.get_bytes(key)
    a._path(key).write_bytes(gzip.compress(b"\0" * (50 << 20)))
    with pytest.raises((ResourceLimitExceeded, VerificationError)):
        a.get_bytes(key, max_bytes=1 << 20)
    bomb = zlib.compress(b"\0" * (100 << 20), 9)
    store = MatrixStore(tmp_path / "m.db")
    k = store.put(SMALL)
    plans = FormulaStore(tmp_path / "f.db")
    p = plans.put(MatrixEngine().plan(SMALL, SMALL))
    chunks = SparseChunkStore(tmp_path / "c.db")
    root = chunks.put(SMALL)
    assert store.get(k) == SMALL and plans.get(p).left_shape == (16, 16) and chunks.get(root) == SMALL
    for path, table, column in (("m.db", "matrices", "payload"), ("f.db", "formula_plans", "payload"), ("c.db", "sq20_chunks", "raw"), ("c.db", "sq20_roots", "raw")):
        with closing(sqlite3.connect(tmp_path / path)) as db, db:
            db.execute(f"UPDATE {table} SET {column}=?", (bomb,))
    tracemalloc.start()
    try:
        for read in (lambda: store.get(k), lambda: plans.get(p), lambda: chunks.get(root)):
            with pytest.raises((ValidationError, ResourceLimitExceeded)):
                read()
        assert tracemalloc.get_traced_memory()[1] < 40e6
    finally:
        tracemalloc.stop()


def test_many_threads_share_one_plan_cache(tmp_path):
    cache = PlanCache(tmp_path, max_bytes=20_000, min_gain=0)
    errors, rng = [], random.Random(1)
    jobs = [[rng.randrange(40) for _ in range(40)] for _ in range(8)]

    def work(names):
        try:
            for n in names:
                want = str(n).encode() * (1000 // len(str(n)))
                if cache.get(str(n), [], lambda want=want: want) != want:
                    errors.append(n)
        except BaseException as exc:
            errors.append(repr(exc))

    threads = [threading.Thread(target=work, args=(j,)) for j in jobs]
    [t.start() for t in threads]
    [t.join(120) for t in threads]
    s = cache.stats
    assert not errors and not any(t.is_alive() for t in threads) and s["hits"] + s["built"] == 320 and s["hits"] > 0 and s["evicted"] > 0
    assert cache.store.size() <= 20_000 and {p.name for p in cache.store.files()} == {e["blob"] for e in json.loads((tmp_path / "plans.json").read_text()).values()} and not list(tmp_path.glob("**/*.tmp"))


def test_an_entry_whose_file_another_process_removed_is_forgotten(tmp_path):
    """The other process evicts between our reading and our writing of the index, so we write its entry back."""
    a, b = (PlanCache(tmp_path, max_bytes=20_000, min_gain=0) for _ in range(2))
    a.get("old", [], lambda: b"o" * 500)
    lost = {e["blob"] for e in json.loads((tmp_path / "plans.json").read_text()).values()}

    def build():
        index = b._load()
        for k in list(index):
            b._drop(index, k)
        b._save(index)
        return b"n" * 500
    a.get("new", [], build)
    index = json.loads((tmp_path / "plans.json").read_text())
    assert {e["blob"] for e in index.values()} == {p.name for p in a.store.files()} and not lost & {e["blob"] for e in index.values()} and len(index) == 1
    assert a.get("old", [], lambda: b"o" * 500) == b"o" * 500 and a.stats["damaged"] == 0


def test_two_processes_share_a_cache_folder(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    import sansqrit
    code = ("import sys, random\nfrom sansqrit.store_a27 import PlanCache\nc = PlanCache(sys.argv[1], max_bytes=20000, min_gain=0)\nr = random.Random(int(sys.argv[2]))\n"
            "for _ in range(150):\n    n = r.randrange(30)\n    w = str(n).encode() * 500\n    assert c.get(str(n), [], lambda: w) == w\nprint('ok')")
    env = {**os.environ, "PYTHONPATH": str(Path(sansqrit.__file__).resolve().parents[1])}
    ps = [subprocess.Popen([sys.executable, "-W", "ignore", "-c", code, str(tmp_path), str(k)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for k in range(2)]
    for p in ps:
        out, err = p.communicate(timeout=180)
        assert p.returncode == 0 and out.strip() == "ok", err[-800:]
    cache = PlanCache(tmp_path, max_bytes=20_000, min_gain=0)
    for p in cache.store.files():
        os.utime(p, (1, 1))
    cache.get("last", [], lambda: b"x")
    index = json.loads((tmp_path / "plans.json").read_text())
    assert {p.name for p in cache.store.files()} == {e["blob"] for e in index.values()} and cache.store.size() <= 20_000
