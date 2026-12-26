"""Experiments and sparse matrices in Parquet files, which other programs (pandas, DuckDB, Spark) can read.

    c = TransitionCatalog("results")
    key = c.add_matrix(sparse_matrix, name="step")
    c.add_experiment("ring", {"angle": 0.3}, {"energy": -1.2}, matrices=[key])
    c.rows(key, 100, 200)          # reads only the needed part of the file

Only entries that are not zero are written. Needs pyarrow.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError


def _arrow():
    try:
        import pyarrow
        import pyarrow.parquet
    except ImportError:
        raise FeatureNotAvailableError("Parquet files need pyarrow: pip install pyarrow") from None
    return pyarrow, pyarrow.parquet


class TransitionCatalog:
    """A folder with one file per matrix (named by its content) and one file per experiment. ``max_entries`` limits the entries of one matrix."""

    def __init__(self, folder: Any, *, max_entries: int = 20_000_000, group: int = 65_536):
        _arrow()
        if max_entries < 1 or group < 1:
            raise ValidationError("positive limits are needed")
        self.folder, self.max_entries, self.group = Path(folder), max_entries, group
        for part in ("matrices", "experiments"):
            (self.folder / part).mkdir(parents=True, exist_ok=True)

    def _write(self, table: Any, path: Path) -> None:
        _, pq = _arrow()
        rough = path.with_suffix(f".{os.getpid()}.tmp")
        pq.write_table(table, rough, compression="zstd", row_group_size=self.group)
        os.replace(rough, path)

    # -- matrices
    def add_matrix(self, matrix: Any, *, name: str = "") -> str:
        """Write a matrix once; the same numbers give the same key and no second file. A plain array is accepted only if at most half of it is different from zero."""
        pa, _ = _arrow()
        if not sparse.issparse(matrix):
            matrix = np.asarray(matrix)
            if matrix.ndim != 2 or 2 * np.count_nonzero(matrix) > matrix.size > 4096:
                raise ValidationError("this catalog is for sparse matrices; keep full ones as arrays")
        m = sparse.csr_matrix(matrix).astype(complex)
        m.sum_duplicates()
        m.eliminate_zeros()
        if m.nnz > self.max_entries:
            raise ResourceLimitExceeded(f"{m.nnz} entries are more than the limit of {self.max_entries}")
        if not np.isfinite(m.data).all():
            raise ValidationError("the matrix must be finite")
        c = m.tocoo()
        rows, columns = c.row.astype(np.int64), c.col.astype(np.int64)
        key = hashlib.sha256(json.dumps(m.shape).encode() + rows.tobytes() + columns.tobytes() + c.data.tobytes()).hexdigest()
        path = self.folder / "matrices" / f"{key}.parquet"
        if not path.exists():
            head = {b"sansqrit": json.dumps({"schema": "sansqrit.transitions/1", "shape": [int(k) for k in m.shape], "name": str(name)}).encode()}
            self._write(pa.table({"row": rows, "column": columns, "real": c.data.real, "imag": c.data.imag}).replace_schema_metadata(head), path)
        return key

    def _path(self, key: str) -> Path:
        path = self.folder / "matrices" / f"{key}.parquet"
        if len(key) != 64 or set(key) - set("0123456789abcdef") or not path.exists():
            raise ValidationError("there is no such matrix")
        return path

    def _head(self, path: Path) -> dict[str, Any]:
        _, pq = _arrow()
        try:
            head = json.loads(pq.read_schema(path).metadata[b"sansqrit"])
            if head["schema"] != "sansqrit.transitions/1":
                raise KeyError
            return head
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValidationError("this file was not written by a transition catalog") from exc

    def matrix(self, key: str) -> sparse.csr_matrix:
        """Read a matrix; its content is checked against its key."""
        _, pq = _arrow()
        path = self._path(key)
        shape, t = tuple(self._head(path)["shape"]), pq.read_table(path)
        rows, columns = (t[k].to_numpy() for k in ("row", "column"))
        data = np.empty(len(rows), complex)
        data.real, data.imag = t["real"].to_numpy(), t["imag"].to_numpy()
        if hashlib.sha256(json.dumps(shape).encode() + rows.tobytes() + columns.tobytes() + data.tobytes()).hexdigest() != key:
            raise ValidationError("the file is damaged")
        return sparse.csr_matrix((data, (rows, columns)), shape=shape)

    def rows(self, key: str, first: int, last: int) -> sparse.csr_matrix:
        """Rows ``first`` to ``last`` (not included). Parts of the file without these rows are skipped."""
        _, pq = _arrow()
        path = self._path(key)
        shape = self._head(path)["shape"]
        if not 0 <= first <= last <= shape[0]:
            raise ValidationError("there are no such rows")
        t = pq.read_table(path, filters=[("row", ">=", first), ("row", "<", last)])
        return sparse.csr_matrix((t["real"].to_numpy() + 1j * t["imag"].to_numpy(), (t["row"].to_numpy() - first, t["column"].to_numpy())), shape=(last - first, shape[1]))

    # -- experiments
    def add_experiment(self, name: str, settings: Mapping[str, Any], results: Mapping[str, float], *, matrices: Sequence[str] = ()) -> str:
        """Settings (text, numbers) and results (numbers) of one run, with the matrices that it used."""
        pa, _ = _arrow()
        for m in matrices:
            self._path(m)
        try:
            text = json.dumps(dict(settings), sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValidationError("settings must be numbers, text, lists or dictionaries") from exc
        if not results or not all(isinstance(v, (int, float, np.number)) and math.isfinite(v) for v in results.values()):
            raise ValidationError("results must be finite numbers with names")
        key = hashlib.sha256(json.dumps([name, text, sorted((k, float(v)) for k, v in results.items()), list(matrices)]).encode()).hexdigest()
        n = len(results)
        self._write(pa.table({"experiment": [key] * n, "name": [str(name)] * n, "settings": [text] * n, "result": [str(k) for k in results], "value": [float(v) for v in results.values()], "matrices": pa.array([list(matrices)] * n, pa.list_(pa.string()))}), self.folder / "experiments" / f"{key}.parquet")
        return key

    def experiments(self, *, name: str | None = None) -> list[dict[str, Any]]:
        """All experiments, or those with one name."""
        pa, pq = _arrow()
        out: dict[str, dict[str, Any]] = {}
        for path in sorted((self.folder / "experiments").glob("*.parquet")):
            for r in pq.read_table(path, filters=None if name is None else [("name", "=", name)]).to_pylist():
                e = out.setdefault(r["experiment"], {"key": r["experiment"], "name": r["name"], "settings": json.loads(r["settings"]), "results": {}, "matrices": r["matrices"]})
                e["results"][r["result"]] = r["value"]
        return list(out.values())


def io_study(matrix: Any, folder: Any, *, repeats: int = 3) -> dict[str, dict[str, float]]:
    """Time to write and read, time for one percent of the rows, and size, against SciPy's own file (npz, with and without compression) and text. All are read back and compared."""
    import csv
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    m = sparse.csr_matrix(matrix).astype(complex)
    first = m.shape[0] // 2
    last = first + max(1, m.shape[0] // 100)

    def clock(f, count=repeats):
        best, value = math.inf, None
        for _ in range(count):
            t = time.perf_counter()
            value = f()
            best = min(best, time.perf_counter() - t)
        return best, value

    def check(a, b, name):
        if a.shape != b.shape or (a != b).nnz:
            raise ValidationError(f"{name} gave back other numbers")
    out: dict[str, dict[str, float]] = {}
    c = TransitionCatalog(folder / "catalog")

    def write_parquet():
        for p in (folder / "catalog" / "matrices").glob("*.parquet"):
            p.unlink()
        return c.add_matrix(m)
    w, key = clock(write_parquet)
    r, back = clock(lambda: c.matrix(key))
    check(back, m, "Parquet")
    s, part = clock(lambda: c.rows(key, first, last))
    check(part, m[first:last], "Parquet")
    out["parquet"] = {"bytes": c._path(key).stat().st_size, "write_seconds": w, "read_seconds": r, "part_seconds": s}
    for name, packed in (("npz", False), ("npz, compressed", True)):
        path = folder / f"{'packed' if packed else 'plain'}.npz"
        w, _ = clock(lambda: sparse.save_npz(path, m, compressed=packed))
        r, back = clock(lambda: sparse.load_npz(path))
        check(back, m, name)
        s, _ = clock(lambda: sparse.load_npz(path)[first:last])
        out[name] = {"bytes": path.stat().st_size, "write_seconds": w, "read_seconds": r, "part_seconds": s}
    path, coo = folder / "plain.csv", m.tocoo()

    def write_text():
        with open(path, "w", newline="") as f:
            csv.writer(f).writerows((i, j, v.real, v.imag) for i, j, v in zip(coo.row.tolist(), coo.col.tolist(), coo.data.tolist()))

    def read_text():
        a = np.loadtxt(path, delimiter=",", ndmin=2)
        return sparse.csr_matrix((a[:, 2] + 1j * a[:, 3], (a[:, 0].astype(int), a[:, 1].astype(int))), shape=m.shape)
    w, _ = clock(write_text, 1)
    r, back = clock(read_text, 1)
    check(back, m, "text")
    out["text"] = {"bytes": path.stat().st_size, "write_seconds": w, "read_seconds": r, "part_seconds": r}
    return out


__all__ = ["TransitionCatalog", "io_study"]
