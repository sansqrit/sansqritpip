"""ME-070: the storage format as documented. CMP-120: Quil checked by pyQuil."""
import hashlib
import json
import math
import sqlite3
import struct
from contextlib import closing

import numpy as np
import pytest
import scipy.sparse
from a41_circuits import random_circuit

from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError, VerificationError
from sansqrit.matrix_a20 import SparseChunkStore, encode_row
from sansqrit.matrix_engine import SparseMatrix
from sansqrit.quantum.circuit_ir import INSTRUCTION_SET, CircuitIR
from sansqrit.quil_a42 import check_quil, to_quil


# ---- a reader written from docs/MATRIX_FORMAT.md alone -------------------
def codes(raw, width, count):
    bits = "".join(f"{b:08b}" for b in raw)
    assert set(bits[width * count:]) <= {"0"}
    return [int(bits[i * width:(i + 1) * width], 2) for i in range(count)]


def read_chunk(raw):
    magic, B, n, D, C, u = struct.unpack(">4sHIHHI", raw[:18])
    assert magic == b"SQR1"
    values = [complex(*struct.unpack("<dd", raw[18 + 16 * i:34 + 16 * i])) for i in range(u)]
    at = 18 + 16 * u
    split = at + math.ceil(D * n / 8)
    columns = []
    for code in codes(raw[at:split], D, n):
        columns.append(code if not columns else columns[-1] + code + 1)
    return columns, [values[k] for k in codes(raw[split:], C, n)]


def read_matrix(path, root):
    with closing(sqlite3.connect(path)) as db:
        def blob(table, key):
            raw = db.execute(f"SELECT raw FROM {table} WHERE hash=?", (key,)).fetchone()[0]
            assert hashlib.sha256(raw).hexdigest() == key
            return raw

        head = json.loads(blob("sq20_roots", root))
        assert head["format"] == "SQCSR1"
        entries = {}
        for row, keys in head["rows"]:
            for key in keys:
                for column, value in zip(*read_chunk(blob("sq20_chunks", key))):
                    entries[(int(row), column)] = value
        assert len(entries) == head["nnz"]
        return tuple(map(int, head["shape"])), entries


@pytest.mark.parametrize("seed", range(5))
def test_documented_reader_agrees_with_library_and_scipy(tmp_path, seed):
    a = scipy.sparse.random(40, 3000, density=0.01, random_state=seed, dtype=float).tocsr()
    a = (a + 1j * a.multiply(0.5)).tocoo()
    entries = sorted((int(i), int(j), complex(v)) for i, j, v in zip(a.row, a.col, a.data))
    path = str(tmp_path / "m.db")
    store = SparseChunkStore(path, chunk_entries=7)
    root = store.put(SparseMatrix((40, 3000), tuple(entries)))
    shape, found = read_matrix(path, root)
    assert shape == (40, 3000) and found == {(i, j): v for i, j, v in entries}


def test_golden_bytes_and_wide_coordinates(tmp_path):
    raw = encode_row([1, 4, 5], [1, -1j, 1], coordinate_bits=3)
    assert raw.hex() == "535152310003000000030002000100000002" + struct.pack("<dddd", 1, 0, -0.0, -1).hex() + "60" + "40"
    assert read_chunk(raw) == ([1, 4, 5], [1, -1j, 1])
    wide = 1 << 300
    path = str(tmp_path / "w.db")
    root = SparseChunkStore(path).put(SparseMatrix((wide, wide), ((wide - 1, 0, 1), (wide - 1, wide - 1, 2))))
    assert read_matrix(path, root)[1] == {(wide - 1, 0): 1, (wide - 1, wide - 1): 2}


def test_the_guide_is_packaged_with_these_facts():
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / "docs" / "MATRIX_FORMAT.md").read_text(encoding="utf-8")
    assert "SQCSR1" in text and "SQR1" in text


# ---- Quil -----------------------------------------------------------------
def every_gate():
    rng = np.random.default_rng(4)
    out = []
    for name, spec in INSTRUCTION_SET.items():
        arity, params = tuple(spec)[0], tuple(spec)[1]
        k = arity or 3
        out.append((name, k, [float(x) for x in rng.uniform(-3, 3, params)]))
    return out


@pytest.mark.parametrize("name,k,params", every_gate(), ids=lambda v: v if isinstance(v, str) else "")
def test_every_gate_is_accepted_and_acts_the_same(name, k, params):
    pytest.importorskip("pyquil")
    c = CircuitIR(k + 1).append(name, list(range(k, 0, -1)), params)
    assert check_quil(c)["accepted"]


def test_random_circuits_phase_and_measurement():
    pytest.importorskip("pyquil")
    for seed in range(5):
        c = random_circuit(4, 30, seed, "H T Rz Rx CNOT CZ Toffoli".split())
        c.global_phase = 0.3 * seed
        c.measure(0, 0) if c.n_clbits else None
        assert check_quil(c)["largest_difference"] < 1e-9
    c = CircuitIR(2, 2).h(0).cx(0, 1).measure(0, 0).measure(1, 1)
    assert check_quil(c)["accepted"] and to_quil(c).startswith("DECLARE ro BIT[2]")
    with pytest.raises(VerificationError, match="differently"):
        check_quil(c, to_quil(c).replace("H 0", "X 0"))
    with pytest.raises(VerificationError, match="does not accept"):
        check_quil(c, "NOT QUIL (")
    with pytest.raises(FeatureNotAvailableError):
        check_quil(CircuitIR(1, 1).measure(0, 0).h(0))


def test_quil_refuses():
    with pytest.raises(FeatureNotAvailableError):
        to_quil(CircuitIR(1).reset(0))
    with pytest.raises(ResourceLimitExceeded):
        to_quil(CircuitIR(8).append("MCX", range(8)))
    from sansqrit.quantum.circuit_ir import Parameter
    with pytest.raises(ValidationError):
        to_quil(CircuitIR(1).rx(Parameter("a"), 0))
