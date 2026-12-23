"""The SMX6 file format: every layout and codec against SciPy and Python integers, partial reads, damage and hostile files."""
import hashlib
import json
import os
import random
import struct
import tracemalloc
import zlib

import numpy as np
import pytest
import scipy.sparse as sp

from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from sansqrit.matrix_engine import SparseMatrix
from sansqrit.smx_a27 import CODECS, LAYOUTS, MAGIC, SmxError, SmxFile, compress, decompress, encode_smx, write_smx


def examples():
    rng = np.random.default_rng(3)
    out = {
        "random": sp.random(90, 70, 0.05, random_state=4, format="csr") * (1 + 2j),
        "band": sp.diags([np.arange(1, 100), np.ones(100), -np.ones(98)], [-1, 0, 2], shape=(100, 100)),
        "blocks": sp.block_diag([rng.normal(size=(4, 4)) for _ in range(12)]),
        "full": rng.normal(size=(17, 9)) + 1j * rng.normal(size=(17, 9)),
        "row": np.arange(1, 40).reshape(1, -1).astype(float),
        "column": np.arange(1, 40).reshape(-1, 1).astype(float),
        "empty": sp.csr_matrix((5, 6)),
        "one": np.array([[2.5]]),
        "corner": sp.csr_matrix(([1j], ([1199], [1199])), shape=(1200, 1200)),
    }
    return {k: (v, np.asarray(v.todense()) if sp.issparse(v) else v) for k, v in out.items()}


EXAMPLES = examples()


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("name", EXAMPLES)
def test_every_layout_returns_the_same_matrix(name, layout):
    matrix, dense = EXAMPLES[name]
    for codec, size in (("raw", 16), ("bitshuffle+zlib", 64), ("shuffle+zlib", 4096)):
        data, report = encode_smx(matrix, layout=layout, codec=codec, part_entries=size, block=3)
        f = SmxFile(data)
        assert f.layout == layout and f.nnz == np.count_nonzero(dense) == report["nnz"]
        assert np.array_equal(f.read().to_dense(max_bytes=1 << 30), dense)  # exactly, not approximately
        x = np.random.default_rng(1).normal(size=dense.shape[1]) + 1j
        assert np.allclose(f.apply(x), dense @ x, rtol=1e-12, atol=1e-12)
        rng = random.Random(2)
        for _ in range(12):
            i, j = rng.randrange(dense.shape[0]), rng.randrange(dense.shape[1])
            assert f.entry(i, j) == dense[i, j]
        a, b = sorted(rng.randrange(dense.shape[0] + 1) for _ in range(2))
        x0, y0 = sorted(rng.randrange(dense.shape[1] + 1) for _ in range(2))
        want = {(a + int(i), x0 + int(j)): dense[a + i, x0 + j] for i, j in zip(*np.nonzero(dense[a:b, x0:y0]))}
        assert f.window(a, b, x0, y0) == want and list(f.window(a, b, x0, y0)) == sorted(want)


@pytest.mark.parametrize("layout", ["coo", "csr", "csc", "bsr", "bitmap"])
def test_positions_of_500_bits(layout):
    n = 1 << 500
    rng = random.Random(5)
    base = rng.randrange(n - 100)
    entries = {(base + rng.randrange(40), base + rng.randrange(40)): complex(rng.random(), k) for k in range(1, 60)}
    if layout in ("coo", "bitmap", "bsr"):
        entries |= {(0, n - 1): 1.0, (n - 1, 0): -1j, (n - 1, n - 1): 2.0, ((1 << 64) + 1, (1 << 63)): 3.0}  # around the limits of machine integers
    m = SparseMatrix.from_entries((n, n), entries)
    f = SmxFile(encode_smx(m, layout=layout, codec="shuffle+zlib", part_entries=16)[0])
    assert f.read() == m and f.shape == (n, n)
    i, j = max(entries)
    assert f.entry(i, j) == entries[i, j] and f.entry(i, j - 1 if j else 1) == entries.get((i, j - 1 if j else 1), 0)
    with pytest.raises(ResourceLimitExceeded):
        encode_smx(SparseMatrix((n * 2, 1), ()))
    with pytest.raises(ResourceLimitExceeded):
        encode_smx(SparseMatrix.from_entries((n, n), {(0, 0): 1.0, (n - 1, 0): 1.0}), layout="csr")


def test_index_arrays_agree_with_scipy():
    m, _ = EXAMPLES["random"]
    csr, csc = m.tocsr(), m.tocsc()
    for layout, want in (("csr", csr), ("csc", csc)):
        want.sort_indices()
        data, report = encode_smx(m, layout=layout, codec="raw", part_entries=1 << 16)
        f = SmxFile(data)
        [p] = f.parts
        body = data[-sum(p["packed"]):]
        first, _, low, _ = p["at"] if layout == "csr" else (p["at"][2], p["at"][3], p["at"][0], p["at"][1])
        ptr = np.frombuffer(body[:p["raw"][0]], "<u4")
        idx = np.frombuffer(body[p["raw"][0]:p["raw"][0] + p["raw"][1]], np.uint8).astype(int) + low
        assert np.array_equal(ptr, want.indptr[first:first + len(ptr)]) and np.array_equal(idx, want.indices)
        assert p["raw"][0] == 4 * len(ptr)  # what the pointers cost


def test_values_keep_their_bits():
    tiny = np.nextafter(0, 1)
    v = [complex(-0.0, 1.0), complex(1.0, -0.0), complex(tiny, -tiny), complex(1e308, -1e-308), complex(0.1 + 0.2, 0.3), complex(1.0, 0.0)]
    m = SparseMatrix.from_entries((6, 6), {(k, k): x for k, x in enumerate(v)})
    bits = lambda x: np.array(x, "<c16").tobytes()
    for codec in CODECS:
        got = SmxFile(encode_smx(m, codec=codec)[0]).read()
        assert [bits(e[2]) for e in got.entries] == [bits(x) for x in v]
    real = SparseMatrix.from_entries((2, 2), {(0, 0): 1.5, (1, 1): -2.0})
    assert SmxFile(encode_smx(real)[0]).real and not SmxFile(encode_smx(SparseMatrix.from_entries((2, 2), {(0, 0): complex(1.5, -0.0)}))[0]).real
    for bad in (np.array([[np.nan]]), np.array([[np.inf]]), np.array([[(1 << 53) + 1]]), np.array([["a"]]), np.zeros(3), np.zeros((0, 3))):
        with pytest.raises(ValidationError):
            encode_smx(bad)
    if np.dtype(np.longdouble).itemsize > 8:
        with pytest.raises(ValidationError):
            encode_smx(np.ones((1, 1), np.longdouble))


@pytest.mark.parametrize("codec", CODECS)
def test_codecs_are_reversible_for_every_length(codec):
    rng = random.Random(7)
    for n in [*range(0, 40), 1000, 4097]:
        for item in (1, 3, 8, 63):
            raw = rng.randbytes(n) if n % 2 else bytes(rng.randrange(3) for _ in range(n))
            packed = compress(raw, codec, item)
            assert decompress(packed, codec, item, n) == raw
            if n:
                with pytest.raises(SmxError):
                    decompress(packed, codec, item, n - 1)
            with pytest.raises(SmxError):
                decompress(packed, codec, item, n + 1)


def test_auto_takes_the_smallest_of_the_tried_ones():
    chosen = {}
    for name, (matrix, _) in EXAMPLES.items():
        data, r = encode_smx(matrix)
        sizes = {k: v for k, v in r["tried"].items() if isinstance(v, int)}
        assert len(data) == r["bytes"] == min(sizes.values()) and sizes[f"{r['layout']} {r['codec']}"] == len(data)
        assert not any("zstd" in k for k in sizes)  # so that every supported Python can read the file
        chosen[name] = r["layout"]
    assert chosen["full"] == "dense" and len(set(chosen.values())) >= 3
    m = sp.random(2000, 2000, 0.01, random_state=1)
    small, quick = encode_smx(m)[1], encode_smx(m, optimize="access")[1]
    assert quick["largest_part"] < small["largest_part"] and quick["bytes"] > small["bytes"]


def test_a_question_reads_only_the_parts_it_needs(tmp_path):
    rng = np.random.default_rng(2)
    m = sp.csr_matrix((rng.normal(size=200_000), (rng.integers(20000, size=200_000), rng.integers(20000, size=200_000))), shape=(20000, 20000))
    write_smx(tmp_path / "m.smx", m, layout="csr", codec="shuffle+zlib", part_entries=1024)
    with SmxFile(tmp_path / "m.smx") as f:
        start = f.stats["bytes_read"]
        r, c = m.nonzero()
        assert f.entry(int(r[5000]), int(c[5000])) == m[r[5000], c[5000]]
        assert f.stats["parts"] <= 2 and f.stats["bytes_read"] - start < f.size / 50
        assert f.rows(100, 110) == {(int(i), int(j)): m[i, j] for i, j in zip(r, c) if 100 <= i < 110}
        assert f.stats["parts"] <= 4
    wide = SparseMatrix.from_entries((1 << 500,) * 2, {(k << 480, k): 1.0 for k in range(1, 3000)})
    f = SmxFile(encode_smx(wide, layout="coo", part_entries=64)[0])
    assert f.entry(1500 << 480, 1500) == 1 and f.stats["parts"] == 1 and len(f.parts) == 47


@pytest.mark.parametrize("mapped", [False, True])
def test_a_product_stays_within_the_memory_budget(tmp_path, mapped):
    m = sp.random(3000, 3000, 0.06, random_state=3, format="csr")
    write_smx(tmp_path / "m.smx", m, layout="csr", codec="shuffle+zlib", part_entries=4096)
    x = np.random.default_rng(0).normal(size=3000)
    want = m @ x
    with SmxFile(tmp_path / "m.smx", mapped=mapped, max_part=1 << 20) as f:
        plain = sum(sum(p["raw"]) for p in f.parts)
        tracemalloc.start()
        try:
            got = f.apply(x)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert np.allclose(got, want, rtol=1e-12) and plain > 5e6 and peak < 1.5e6
    with SmxFile(tmp_path / "m.smx", max_part=1000) as f, pytest.raises(ResourceLimitExceeded):
        f.apply(x)


# ------------------------------------------------------------------ damage and hostile files
def forge(data, change, fix_digest=True):
    n = struct.unpack("<I", data[4:8])[0]
    h = json.loads(data[40:40 + n])
    change(h)
    head = json.dumps(h, sort_keys=True, separators=(",", ":")).encode()
    return MAGIC + struct.pack("<I", len(head)) + (hashlib.sha256(head).digest() if fix_digest else data[8:40]) + head + data[40 + n:]


def everything(data, **k):
    f = SmxFile(data, **k)
    return f.read()


def test_every_changed_byte_is_noticed():
    data, _ = encode_smx(EXAMPLES["random"][0], layout="csr", part_entries=64)
    rng = random.Random(1)
    for k in [0, 4, 8, 39, 40, len(data) - 1, *(rng.randrange(len(data)) for _ in range(150))]:
        bad = bytearray(data)
        bad[k] ^= 1 << rng.randrange(8)
        with pytest.raises((SmxError, ResourceLimitExceeded)):
            everything(bytes(bad))
    for k in (0, 3, 39, 100, len(data) - 1):
        with pytest.raises(SmxError):
            everything(data[:k])
    with pytest.raises(SmxError):
        everything(data + b"x")


def test_headers_with_a_valid_digest_but_wrong_content_are_refused():
    data, _ = encode_smx(EXAMPLES["random"][0], layout="csr", part_entries=64)
    n = lambda key, value: lambda h: h.__setitem__(key, value)
    p = lambda key, value: lambda h: h["parts"][1].__setitem__(key, value)
    for change in (n("version", 2), n("version", None), n("shape", ["5a"]), n("shape", ["0", "46"]), n("shape", ["1" + "0" * 130, "46"]), n("nnz", 5), n("nnz", -1), n("nnz", "5"), n("layout", "tree"), n("codec", "none+zip"), n("codec", "raw"), n("real", 0),
                   n("real", True), n("parts", 5), n("meta", []), p("offset", 0), p("n", 3), p("items", [4, 1, 1]), p("items", [4, 0, 1, 8]), p("raw", [1 << 40, 1, 1, 1]), p("at", ["0", "ffff", "0", "1"]), p("sha256", "0" * 64), p("side", -1),
                   lambda h: h.pop("codec"), lambda h: h["parts"].reverse(), lambda h: h["parts"].pop(), lambda h: h["parts"][0].pop("n")):
        with pytest.raises((SmxError, ResourceLimitExceeded)):
            everything(forge(data, change))
    everything(forge(data, n("meta", {"a": "b"})))  # the harness itself leaves a valid file valid


def test_bombs_are_refused_without_large_allocations():
    bomb = zlib.compress(b"\0" * (200 << 20), 9)
    part = {"at": ["0", "1", "0", "1"], "n": 1, "side": 0, "items": [1, 1, 1, 8], "raw": [1, 1, 0, 8], "packed": [len(bomb), 0, 0, 0], "offset": 0, "sha256": hashlib.sha256(bomb).hexdigest()}
    head = json.dumps({"version": 1, "shape": ["1", "1"], "nnz": 1, "real": True, "layout": "coo", "codec": "zlib", "parts": [part], "meta": {}}).encode()
    small = MAGIC + struct.pack("<I", len(head)) + hashlib.sha256(head).digest() + head + bomb
    large = forge(small, lambda h: h["parts"][0].update(raw=[200 << 20, 1, 0, 8]))
    tracemalloc.start()
    try:
        for data in (small, large):
            with pytest.raises((SmxError, ResourceLimitExceeded)):
                everything(data)
        with pytest.raises(ResourceLimitExceeded):
            SmxFile(MAGIC + struct.pack("<I", 0xFFFFFFFF) + b"\0" * 40)
        with pytest.raises(ResourceLimitExceeded):
            everything(encode_smx(np.eye(50))[0], max_part=100)
        with pytest.raises(ResourceLimitExceeded):
            SmxFile(encode_smx(np.eye(50))[0]).read(max_entries=49)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 5e6


@pytest.mark.parametrize("layout", LAYOUTS)
def test_random_forgeries_never_return_a_wrong_matrix_silently_or_crash(layout):
    """Parts are changed and their digests recomputed: the reader must refuse them or return a matrix of the stated size."""
    data, _ = encode_smx(EXAMPLES["blocks"][0], layout=layout, codec="raw", part_entries=64)
    n = struct.unpack("<I", data[4:8])[0]
    base = 40 + n
    rng = random.Random(layout)
    refused = 0
    for _ in range(120):
        body = bytearray(data[base:])
        for _ in range(rng.randrange(1, 4)):
            body[rng.randrange(len(body))] = rng.randrange(256)

        def fix(h, body=body):
            for p in h["parts"]:
                p["sha256"] = hashlib.sha256(body[p["offset"]:p["offset"] + sum(p["packed"])]).hexdigest()

        try:
            m = everything(forge(data[:base] + bytes(body), fix))
            assert m.shape == (48, 48) and m.nnz == 192
        except ValidationError:
            refused += 1
    assert refused or layout in ("dense", "bsr")


def test_writing_is_all_or_nothing(tmp_path, monkeypatch):
    p = tmp_path / "m.smx"
    write_smx(p, np.eye(3), meta={"source": "test"})
    old = p.read_bytes()
    monkeypatch.setattr(os, "replace", lambda *a: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(OSError):
        write_smx(p, np.eye(4))
    assert p.read_bytes() == old and [x.name for x in tmp_path.iterdir()] == ["m.smx"] and SmxFile(old).meta == {"source": "test"}


def test_zstandard_needs_a_new_python():
    if any("zstd" in c for c in CODECS):
        m = EXAMPLES["random"][0]
        f = SmxFile(encode_smx(m, codec="shuffle+zstd")[0])
        assert np.array_equal(f.read().to_dense(), np.asarray(m.todense()))
    else:
        with pytest.raises(FeatureNotAvailableError):
            compress(b"abc", "zstd")
        with pytest.raises(FeatureNotAvailableError):
            decompress(b"abc", "zstd", 1, 3)
    with pytest.raises(ValidationError):
        encode_smx(np.eye(2), codec="lz4")
