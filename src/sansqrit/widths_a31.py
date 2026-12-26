"""Sizes for 1 to 500 qubits: exact integers, a workbook with formulas, and a check of such a workbook.

    export_widths("widths.xlsx")
    r = reconcile_widths("widths.xlsx")
    r["exact"], r["estimates"], r["different"]
    catalog_footprint((10, 500))["patterns"]          # placements of every gate as exact numbers, and what is really stored

A spreadsheet calculates with about 15 digits. It holds powers of two exactly, but sizes in gigabytes and logarithms are estimates of
numbers that this module knows exactly. ``reconcile_widths`` calculates every formula again with fractions and says for each cell which of the two it is.
"""
from __future__ import annotations

import math
import re
from fractions import Fraction
from pathlib import Path
from typing import Any

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError

BYTES, TERM_BYTES = 16, 32
HEAD = ("Logical qubits", "Matrix side 2^n (approx)", "Dense matrix entries (approx)", "Dense state GB", "Dense matrix GB", "Dense matrix TB", "log10 naïve product terms",
        "log10 expanded terms bytes (illustrative)", "GHZ active amplitudes", "Reusable template families", "Matrix side, exact", "Dense matrix entries, exact")
_TOKEN = re.compile(r"\s*(?:(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)|(LOG10)\(|(\$?[A-Z]{1,3}\$?\d{1,7})|([-+*/^()]))")


def width_row(qubits: int) -> dict[str, Any]:
    """Exact sizes for one width. Logarithms are floats and marked as estimates by their name."""
    if type(qubits) is not int or not 1 <= qubits <= 500:
        raise ValidationError("qubits must be a whole number from 1 to 500")
    side = 1 << qubits
    return {"qubits": qubits, "side": side, "entries": side * side, "state_bytes": BYTES * side, "matrix_bytes": BYTES * side * side, "product_terms": side ** 3, "expanded_bytes": TERM_BYTES * side ** 3,
            "log10_product_terms_estimate": 3 * qubits * math.log10(2), "ghz_amplitudes": 2, "template_families": 3}


def _openpyxl():
    try:
        import openpyxl
        return openpyxl
    except ImportError as exc:
        raise FeatureNotAvailableError("workbooks need openpyxl; run: pip install sansqrit[data]") from exc


def export_widths(path: str | Path) -> int:
    """Write the 500 widths as a workbook: formulas that a spreadsheet calculates, and next to them the exact integers as text."""
    book = _openpyxl().Workbook()
    ws = book.active
    ws.title = "Widths"
    ws["A1"], ws["B1"], ws["C1"], ws["D1"] = "Bytes of a complex number", BYTES, "Bytes of an expanded term", TERM_BYTES
    ws["A2"] = "Columns B to H are calculated by the spreadsheet with about 15 digits. Columns K and L are exact."
    ws.append([])
    ws.append(list(HEAD))
    for n in range(1, 501):
        r, x = n + 4, width_row(n)
        ws.append([n, f"=2^A{r}", f"=B{r}^2", f"=B{r}*$B$1/1000000000", f"=C{r}*$B$1/1000000000", f"=E{r}/1000", f"=3*A{r}*LOG10(2)", f"=G{r}+LOG10($D$1)", 2, 3, str(x["side"]), str(x["entries"])])
    ws.freeze_panes = "B5"
    book.save(path)
    return 500


class _Sheet:
    """Calculates the formulas of one sheet. Values are fractions; a logarithm makes them floats."""

    def __init__(self, cells: dict[str, Any]):
        self.cells, self.known, self.open = cells, {}, set()

    def value(self, name: str) -> Fraction | float:
        name = name.replace("$", "")
        if name in self.known:
            return self.known[name]
        if name in self.open or len(self.open) > 200:
            raise ValidationError(f"the formulas around {name} form a circle or a very long chain")
        raw = self.cells.get(name)
        if isinstance(raw, bool) or not isinstance(raw, (int, float, str)) or isinstance(raw, str) and not raw.startswith("="):
            raise ValidationError(f"cell {name} holds no number")
        self.open.add(name)
        self.known[name] = out = self.formula(raw[1:]) if isinstance(raw, str) else Fraction(raw)
        self.open.discard(name)
        return out

    def formula(self, text: str) -> Fraction | float:
        items, at = [], 0
        while at < len(text.rstrip()):
            m = _TOKEN.match(text, at)
            if not m:
                raise FeatureNotAvailableError(f"cannot calculate {text[at:at + 20]!r}; known are + - * / ^, cells, numbers and LOG10")
            items.append(("number", m[1]) if m[1] else ("log", "") if m[2] else ("cell", m[3]) if m[3] else (m[4], ""))
            at = m.end()
        self_, k = self, 0

        def peek() -> str:
            return items[k][0] if k < len(items) else "end"

        def take() -> tuple[str, str]:
            nonlocal k
            if k >= len(items):
                raise ValidationError(f"the formula {text!r} is not complete")
            k += 1
            return items[k - 1]

        def total():
            x = product()
            while peek() in "+-" and peek() != "end":
                op, y = take()[0], product()
                x = _do(lambda a, b: a + b if op == "+" else a - b, x, y)
            return x

        def product():
            x = power()
            while peek() in {"*", "/"}:
                op, y = take()[0], power()
                if op == "/" and y == 0:
                    raise ValidationError(f"division by zero in {text!r}")
                x = _do(lambda a, b: a * b if op == "*" else a / b, x, y)
            return x

        def power():
            x = atom()
            while peek() == "^":  # spreadsheets calculate powers from left to right
                take()
                y = atom()
                if not isinstance(y, Fraction) or y.denominator != 1 or abs(y) > 10_000 or not isinstance(x, Fraction):
                    raise FeatureNotAvailableError("only whole powers up to 10000 of exact numbers")
                x = x ** int(y)
            return x

        def atom():
            kind, body = take()
            if kind == "number":
                return Fraction(body)
            if kind == "cell":
                return self_.value(body)
            if kind == "-":
                return -atom()
            if kind == "(" or kind == "log":
                x = total()
                if take()[0] != ")":
                    raise ValidationError(f"a bracket is missing in {text!r}")
                if kind == "log":
                    if x <= 0:
                        raise ValidationError("LOG10 needs a positive number")
                    return _log10(x)
                return x
            raise ValidationError(f"the formula {text!r} is not valid")
        out = total()
        if k != len(items):
            raise ValidationError(f"the formula {text!r} is not valid")
        return out


def _do(f, a, b):
    return f(a, b) if isinstance(a, Fraction) and isinstance(b, Fraction) else f(float(a), float(b))


def _log10(x: Fraction | float) -> float:
    return math.log10(x.numerator) - math.log10(x.denominator) if isinstance(x, Fraction) else math.log10(x)


def reconcile_widths(path: str | Path, sheet: str | None = None, *, tolerance: float = 1e-13, max_bytes: int = 64 << 20, values: dict[str, float] | None = None) -> dict[str, Any]:
    """Calculate all formulas of a sheet again and compare them with the results stored in the workbook and with :func:`width_row`.

    A cell is "exact" when the stored number equals the fraction, an "estimate" when it differs by at most ``tolerance`` of its size,
    and "different" otherwise. "No result" means that no spreadsheet program has calculated the file yet.
    """
    if Path(path).stat().st_size > max_bytes:
        raise ResourceLimitExceeded(f"the workbook is larger than {max_bytes} bytes")
    lib = _openpyxl()
    books = [lib.load_workbook(path, data_only=d) for d in (False, True)]
    name = sheet or books[0].sheetnames[0]
    if name not in books[0].sheetnames:
        raise ValidationError(f"the workbook has no sheet {name!r}")
    ws, results = books[0][name], books[1][name]
    if ws.max_row * ws.max_column > 1_000_000:
        raise ResourceLimitExceeded("more than a million cells")
    cells = {c.coordinate: c.value for row in ws.iter_rows() for c in row if c.value is not None}
    calc, out = _Sheet(cells), {"exact": 0, "estimates": 0, "no_result": 0, "different": [], "largest_gap": 0.0, "widths": 0}
    for at, raw in cells.items():
        if not isinstance(raw, str) or not raw.startswith("="):
            continue
        want, have = calc.value(at), (values or {}).get(at, results[at].value)
        if have is None:
            out["no_result"] += 1
            continue
        if isinstance(have, bool) or not isinstance(have, (int, float)) or not math.isfinite(have):
            out["different"].append((at, repr(have)))
            continue
        given = Fraction(have)
        if isinstance(want, Fraction) and given == want:
            out["exact"] += 1
            continue
        gap = float(abs(given - Fraction(want)) / abs(Fraction(want))) if want else math.inf
        out["largest_gap"] = max(out["largest_gap"], gap)
        if gap <= tolerance:
            out["estimates"] += 1
        else:
            out["different"].append((at, f"stored {have!r}, calculated {float(want)!r}"))
    out["widths"] = _check_widths(cells, calc, out)
    return out


def _check_widths(cells: dict[str, Any], calc: _Sheet, out: dict[str, Any]) -> int:
    """Find the table by its head and compare its exact values with :func:`width_row`."""
    column = {}
    for at, v in cells.items():
        if v in HEAD:
            column[v] = (re.match(r"[A-Z]+", at)[0], int(re.search(r"\d+", at)[0]))
    if not set(HEAD[:3]) <= set(column):
        return 0
    row, n = column[HEAD[0]][1] + 1, 0
    size = {HEAD[1]: lambda x: x["side"], HEAD[2]: lambda x: x["entries"], HEAD[3]: lambda x: Fraction(x["state_bytes"], 10 ** 9), HEAD[4]: lambda x: Fraction(x["matrix_bytes"], 10 ** 9),
            HEAD[5]: lambda x: Fraction(x["matrix_bytes"], 10 ** 12), HEAD[8]: lambda x: x["ghz_amplitudes"], HEAD[9]: lambda x: x["template_families"]}
    while f"{column[HEAD[0]][0]}{row}" in cells:
        q = cells[f"{column[HEAD[0]][0]}{row}"]
        x = width_row(q)
        for title, f in size.items():
            if title in column and calc.value(f"{column[title][0]}{row}") != f(x):
                out["different"].append((f"{column[title][0]}{row}", "differs from the catalogue"))
        for title, key in ((HEAD[10], "side"), (HEAD[11], "entries")):
            if title in column and cells.get(f"{column[title][0]}{row}") != str(x[key]):
                out["different"].append((f"{column[title][0]}{row}", "the exact integer differs"))
        row, n = row + 1, n + 1
    return n


def _pattern(name: str) -> dict[str, Any]:
    """One gate as it is stored: the positions of its entries that can differ from zero, for any angle, and nothing about a width."""
    import json

    import numpy as np

    from .quantum.circuit_ir import INSTRUCTION_SET
    from .quantum.matrices import gate_matrix
    wires, angles = INSTRUCTION_SET[name]
    wires = wires or 3
    seen = np.zeros((1 << wires,) * 2, bool)
    for shift in (0.7345, 1.9123, 2.6111):
        seen |= np.abs(np.asarray(gate_matrix(name, tuple(shift * (k + 1) for k in range(angles)), wires))) > 1e-12
    rows, columns = np.nonzero(seen)
    text = json.dumps({"gate": name, "qubits": wires, "angles": angles, "rows": rows.tolist(), "columns": columns.tolist()}, separators=(",", ":"), sort_keys=True)
    return {"gate": name, "qubits": wires, "angles": angles, "entries": len(rows), "text": text}


def _same_places(name: str, matrix: Any) -> int:
    """How many orders of the gate's own qubits give the same matrix. CZ on (0, 1) and on (1, 0) is one entry of a catalogue, not two."""
    from itertools import permutations

    import numpy as np
    k = int(matrix.shape[0]).bit_length() - 1
    t = matrix.reshape((2,) * 2 * k)
    return sum(np.allclose(t.transpose([*o, *(k + x for x in o)]).reshape(matrix.shape), matrix, atol=1e-12) for o in permutations(range(k)))


def catalog_footprint(widths: Any = (10, 100, 500), *, check_widths: Any = (3, 4, 5), samples: int = 40, seed: int = 0) -> dict[str, Any]:
    """All gates of this package on all places: how many, how large, and how little of it is stored.

    A pattern is stored once for all widths and places. ``places`` and ``entries`` are exact whole numbers. ``full_catalog_bytes_estimate``
    is what one stored record for every place would need; no such catalogue is made. For the small ``check_widths`` every place is really
    built and counted, and ``samples`` random places up to the largest width are compared entry by entry in single rows.
    """
    import numpy as np

    from .expression_a31 import ExpressionGraph
    from .quantum.circuit_ir import INSTRUCTION_SET
    from .quantum.matrices import gate_matrix
    from itertools import permutations
    widths = [widths] if type(widths) is int else list(widths)
    if not widths or any(type(n) is not int or not 1 <= n <= 500 for n in widths) or any(type(n) is not int or not 1 <= n <= 6 for n in check_widths):
        raise ValidationError("widths are from 1 to 500, and widths that are built completely from 1 to 6")
    rng, patterns, checked = np.random.default_rng(seed), [], {"places_built": 0, "entries_built": 0, "rows_compared": 0, "differences": 0}
    for name in INSTRUCTION_SET:
        p = _pattern(name)
        k = p["qubits"]
        values = tuple(0.7345 * (j + 1) for j in range(p["angles"]))
        m = np.asarray(gate_matrix(name, values, k), complex)
        same = _same_places(name, m)
        nothing = np.allclose(m, np.eye(1 << k))  # the identity is one matrix, wherever it is placed
        count = lambda n, k=k, same=same, nothing=nothing: int(n >= k) if nothing else math.perm(n, k) // same
        patterns.append({"gate": name, "qubits": k, "stored_bytes": len(p["text"].encode()), "entries": p["entries"], "same_places": same,
                         "widths": {n: {"places": count(n), "entries_of_one_matrix": p["entries"] << max(0, n - k) if n >= k else 0} for n in widths}})
        for n in check_widths:
            if n < k:
                continue
            graph, different = ExpressionGraph(), set()
            for q in permutations(range(n), k):
                dense = graph.dense(graph.gate(n, m, q))
                different.add((np.round(dense, 9) + 0).tobytes())
                found = int(np.count_nonzero(np.abs(dense) > 1e-12))
                checked["places_built"] += 1
                checked["entries_built"] += found
                checked["differences"] += found != int(np.count_nonzero(np.abs(m) > 1e-12)) << n - k
            checked["differences"] += len(different) != count(n)
    names = list(INSTRUCTION_SET)
    for _ in range(samples):  # large widths: the row of a random place against the definition of the lifted matrix
        name, n = names[rng.integers(len(names))], int(max(widths))
        k = INSTRUCTION_SET[name][0] or 3
        if n < k:
            continue
        q = [int(x) for x in rng.permutation(n)[:k]]
        m = np.asarray(gate_matrix(name, tuple(rng.uniform(-3, 3, INSTRUCTION_SET[name][1])), k), complex)
        row = int("".join(map(str, rng.integers(0, 2, n))), 2)
        graph = ExpressionGraph()
        got = graph.row(graph.gate(n, m, q), row)
        inside = sum((row >> b & 1) << k - 1 - j for j, b in enumerate(q))
        rest = row & ~sum(1 << b for b in q)
        want = {rest | sum((c >> k - 1 - j & 1) << b for j, b in enumerate(q)): m[inside, c] for c in range(1 << k) if abs(m[inside, c]) > 1e-15}
        checked["rows_compared"] += 1
        checked["differences"] += {a for a, v in got.items() if abs(v) > 1e-15} != set(want) or any(abs(got[a] - v) > 1e-15 for a, v in want.items())
    total = {n: sum(p["widths"][n]["places"] for p in patterns) for n in widths}
    return {"patterns": patterns, "stored_patterns": len(patterns), "stored_bytes": sum(p["stored_bytes"] for p in patterns), "places": total,
            "full_catalog_bytes_estimate": {n: sum(p["widths"][n]["places"] * p["stored_bytes"] for p in patterns) for n in widths}, "checked": checked}


__all__ = ["width_row", "export_widths", "reconcile_widths", "catalog_footprint"]
