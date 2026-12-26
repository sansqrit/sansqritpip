"""Formulas as data: a small language for sums of products, templates with versions, and plans that are reused for new values.

    t = registry()["matmul"]                      # C[i,j] = sum(k<n; A[i,k]*B[k,j])
    t.evaluate({"A": a, "B": b})
    plan = t.plan({"A": a.shape, "B": b.shape}, [(0, 0)], patterns={"A": a != 0, "B": b != 0})
    plan.evaluate({"A": a2, "B": b2})             # same positions, other values

The language has numbers, parameters, entries of operands, conj, sums over a stated range, + - and *. Positions may be
calculated with + - * // and %. A formula is read by the parser below and never by Python's; nothing in it can call code.
A plan remembers which template made it. It refuses to work for another version or another formula.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import threading
import time
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError, VerificationError

SCHEMA, PLAN_SCHEMA = "sansqrit.template/1", "sansqrit.template-plan/1"
_TOKEN = re.compile(r"\s*(?:(\d+\.\d*(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+|\d+)|([A-Za-z_]\w*)|(//|[-+*%()\[\],;<=]))")
_MAX_TEXT, _MAX_TOKENS, _MAX_DEPTH, _MAX_PRODUCTS = 10_000, 2_000, 40, 64
_NAME = re.compile(r"[A-Za-z_]\w{0,63}\Z", re.ASCII)
PRECISIONS = {"complex128": np.complex128, "complex64": np.complex64, "float64": np.float64}


# ------------------------------------------------------------------ language
class _Parser:
    """Recursive descent. Values are tuples whose first entry names the kind; ``where`` tells positions and values apart."""

    def __init__(self, text: str):
        if not isinstance(text, str) or len(text) > _MAX_TEXT:
            raise ValidationError(f"a formula is text of at most {_MAX_TEXT} characters")
        self.items, at = [], 0
        end = len(text.rstrip())
        while at < end:
            m = _TOKEN.match(text, at)
            if not m or not text.isascii():
                raise ValidationError(f"unexpected character {text[at:].lstrip()[:1]!r} at place {at + 1}", details={"position": at + 1})
            kind = "number" if m[1] else "name" if m[2] else m[3]
            self.items.append((kind, m[1] or m[2] or m[3], m.start(m.lastindex or 0)))
            at = m.end()
        if len(self.items) > _MAX_TOKENS:
            raise ResourceLimitExceeded(f"a formula has at most {_MAX_TOKENS} symbols")
        self.k = self.depth = 0

    def peek(self) -> str:
        return self.items[self.k][0] if self.k < len(self.items) else "end"

    def fail(self, wanted: str):
        what, place = (repr(self.items[self.k][1]), self.items[self.k][2] + 1) if self.k < len(self.items) else ("the end", None)
        raise ValidationError(f"expected {wanted}, found {what}" + (f" at place {place}" if place else ""), details={"position": place})

    def take(self, kind: str, wanted: str | None = None) -> str:
        if self.peek() != kind:
            self.fail(wanted or repr(kind))
        self.k += 1
        return self.items[self.k - 1][1]

    def chain(self, operators: Mapping[str, str], part) -> tuple:
        self.depth += 1
        if self.depth > _MAX_DEPTH:
            raise ResourceLimitExceeded(f"a formula is nested at most {_MAX_DEPTH} levels deep")
        x = part()
        while self.peek() in operators:
            op = operators[self.take(self.peek())]
            x = (op, x, part())
        self.depth -= 1
        return x

    # positions and sizes: whole numbers only
    def index(self) -> tuple:
        return self.chain({"+": "add", "-": "sub"}, lambda: self.chain({"*": "mul", "//": "div", "%": "mod"}, self.index_atom))

    def index_atom(self) -> tuple:
        if self.peek() == "-":
            self.take("-")
            return ("neg", self.index_atom())
        if self.peek() == "(":
            self.take("(")
            x = self.index()
            self.take(")")
            return x
        if self.peek() == "number":
            text = self.take("number")
            if not text.isdigit() or int(text) >= 1 << 31:
                raise ValidationError(f"a position needs a whole number below 2^31, found {text}")
            return ("int", int(text))
        return ("var", self.take("name", "a position"))

    # values
    def value(self) -> tuple:
        return self.chain({"+": "add", "-": "sub"}, lambda: self.chain({"*": "mul"}, self.atom))

    def atom(self) -> tuple:
        kind = self.peek()
        if kind == "-":
            self.take("-")
            self.depth += 1
            if self.depth > _MAX_DEPTH:
                raise ResourceLimitExceeded(f"a formula is nested at most {_MAX_DEPTH} levels deep")
            x = ("neg", self.atom())
            self.depth -= 1
            return x
        if kind == "(":
            self.take("(")
            x = self.value()
            self.take(")")
            return x
        if kind == "number":
            v = float(self.take("number"))
            if not math.isfinite(v):
                raise ValidationError("a number must be finite")
            return ("num", v)
        name = self.take("name", "a number, a name, '(' or '-'")
        if name == "sum" and self.peek() == "(":
            self.take("(")
            var = self.take("name", "the name of the running position")
            self.take("<")
            bound = self.index()
            self.take(";")
            body = self.value()
            self.take(")")
            return ("sum", var, bound, body)
        if name == "conj" and self.peek() == "(":
            self.take("(")
            x = self.value()
            self.take(")")
            return ("conj", x)
        if self.peek() == "[":
            return ("ref", name, self.places())
        if self.peek() == "(":
            raise ValidationError(f"there is no function {name!r}; only sum and conj")
        return ("par", name)

    def places(self) -> tuple:
        self.take("[")
        out = [self.index()] if self.peek() != "]" else []
        while self.peek() == ",":
            self.take(",")
            out.append(self.index())
        self.take("]")
        return tuple(out)


def parse_formula(text: str) -> tuple:
    """``C[i,j] = sum(k<n; A[i,k]*B[k,j])`` as nested tuples ("set", "C", ("i", "j"), value)."""
    p = _Parser(text)
    name, left = p.take("name", "the name of the result"), p.places()
    if any(x[0] != "var" for x in left) or len({x[1] for x in left}) != len(left):
        raise ValidationError("the left side needs different plain names as positions")
    p.take("=")
    out = ("set", name, tuple(x[1] for x in left), p.value())
    if p.peek() != "end":
        p.fail("the end of the formula")
    return out


_LEVEL = {"add": 1, "sub": 1, "mul": 2, "div": 2, "mod": 2, "neg": 3}
_SIGN = {"add": " + ", "sub": " - ", "mul": "*", "div": "//", "mod": "%"}


def format_formula(tree: tuple, level: int = 0, right: bool = False) -> str:
    """Text of a formula. ``parse_formula(format_formula(t)) == t`` for every tree that the parser can return."""
    kind = tree[0]
    if kind == "set":
        return f"{tree[1]}[{','.join(tree[2])}] = {format_formula(tree[3])}"
    if kind == "num":
        return repr(tree[1]) if not float(tree[1]).is_integer() or abs(tree[1]) >= 1e15 else str(int(tree[1]))
    if kind in {"int", "var", "par"}:
        return str(tree[1])
    if kind == "ref":
        return f"{tree[1]}[{','.join(format_formula(x) for x in tree[2])}]"
    if kind == "sum":
        return f"sum({tree[1]}<{format_formula(tree[2])}; {format_formula(tree[3])})"
    if kind == "conj":
        return f"conj({format_formula(tree[1])})"
    own = _LEVEL[kind]
    text = "-" + format_formula(tree[1], 3) if kind == "neg" else format_formula(tree[1], own) + _SIGN[kind] + format_formula(tree[2], own, True)
    return f"({text})" if own < level or own == level and right else text


def _whole(tree: tuple, known: Mapping[str, Any]) -> Any:
    kind = tree[0]
    if kind == "int":
        return tree[1]
    if kind == "var":
        if tree[1] not in known:
            raise ValidationError(f"unknown position or size {tree[1]!r}")
        return known[tree[1]]
    if kind == "neg":
        return -_whole(tree[1], known)
    a, b = _whole(tree[1], known), _whole(tree[2], known)
    if kind in {"div", "mod"}:
        if np.any(np.asarray(b) <= 0):
            raise ValidationError("a position may be divided only by a positive number")
        return a // b if kind == "div" else a % b
    out = a + b if kind == "add" else a - b if kind == "sub" else a * b
    if not isinstance(out, np.ndarray) and abs(out) >= 1 << 62:
        raise ResourceLimitExceeded("a position or size leaves the range of 62 bits")
    return out


def _names(tree: tuple, kind: str) -> set[str]:
    if tree[0] == kind:
        return {tree[1]}
    return set().union(*(_names(x, kind) for x in _children(tree)), set())


def _children(tree: tuple) -> Iterable[tuple]:
    for x in tree[1:]:
        if isinstance(x, tuple):
            if x and isinstance(x[0], tuple):
                yield from x
            elif x and isinstance(x[0], str) and x[0] in {"num", "par", "ref", "sum", "conj", "neg", "add", "sub", "mul", "int", "var", "div", "mod"} and len(x) > 1:
                yield x


@dataclass(frozen=True)
class _Product:
    factor: float
    parameters: tuple[tuple[str, bool], ...]  # name, conjugated
    entries: tuple[tuple[str, tuple, bool], ...]  # operand, places, conjugated
    loops: tuple[tuple[str, tuple], ...]


def _expand(tree: tuple, conjugate: bool = False) -> list[_Product]:
    """Multiply out. The number of products is limited while it grows, not afterwards."""
    kind = tree[0]
    if kind == "num":
        return [_Product(tree[1], (), (), ())]
    if kind == "par":
        return [_Product(1.0, ((tree[1], conjugate),), (), ())]
    if kind == "ref":
        return [_Product(1.0, (), ((tree[1], tree[2], conjugate),), ())]
    if kind == "conj":
        return _expand(tree[1], not conjugate)
    if kind == "neg":
        return [_Product(-p.factor, p.parameters, p.entries, p.loops) for p in _expand(tree[1], conjugate)]
    if kind == "sum":
        return [_Product(p.factor, p.parameters, p.entries, ((tree[1], tree[2]), *p.loops)) for p in _expand(tree[3], conjugate)]
    a, b = _expand(tree[1], conjugate), _expand(tree[2], conjugate)
    if kind in {"add", "sub"}:
        out = a + ([_Product(-p.factor, p.parameters, p.entries, p.loops) for p in b] if kind == "sub" else b)
    else:
        if len(a) * len(b) > _MAX_PRODUCTS:
            raise ResourceLimitExceeded(f"a formula has at most {_MAX_PRODUCTS} products")
        out = [_Product(p.factor * q.factor, p.parameters + q.parameters, p.entries + q.entries, p.loops + q.loops) for p in a for q in b]
    if len(out) > _MAX_PRODUCTS:
        raise ResourceLimitExceeded(f"a formula has at most {_MAX_PRODUCTS} products")
    return out


# ------------------------------------------------------------------ templates
_FIELDS = {"schema", "id", "version", "operands", "output", "parameters", "formula", "coefficients", "precision", "limits"}
_LIMITS = {"max_terms": 1 << 32, "max_bytes": 1 << 36, "max_positions": 1 << 28}


@dataclass(frozen=True)
class Template:
    """One checked formula. Build it with :meth:`from_dict`."""

    id: str
    version: str
    operands: Mapping[str, tuple[tuple, ...]]
    output: tuple[tuple, ...]
    parameters: tuple[str, ...]
    tree: tuple
    coefficients: str
    precision: tuple[str, ...]
    limits: Mapping[str, int]
    products: tuple[_Product, ...] = field(repr=False, default=())

    @staticmethod
    def from_dict(record: Any) -> "Template":
        if not isinstance(record, Mapping) or set(record) != _FIELDS:
            raise ValidationError(f"a template has exactly these fields: {', '.join(sorted(_FIELDS))}")
        r = record
        if r["schema"] != SCHEMA:
            raise ValidationError(f"unknown template schema {r['schema']!r}")
        if not isinstance(r["id"], str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", r["id"]) or not isinstance(r["version"], str) or not re.fullmatch(r"\d{1,6}\.\d{1,6}", r["version"]):
            raise ValidationError('a template needs an id such as "matmul" and a version such as "1.0"')
        if not isinstance(r["operands"], Mapping) or not 1 <= len(r["operands"]) <= 16 or not isinstance(r["output"], (list, tuple)) or len(r["output"]) > 8:
            raise ValidationError("a template has 1 to 16 operands and a result with at most 8 axes")
        names = [*r["operands"], *(r["parameters"] if isinstance(r["parameters"], (list, tuple)) else [None])]
        if any(not isinstance(n, str) or not _NAME.match(n) or n in {"sum", "conj"} for n in names) or len(set(names)) != len(names):
            raise ValidationError("operands and parameters need different plain names")
        if any(not isinstance(v, (list, tuple)) or len(v) > 8 for v in r["operands"].values()):
            raise ValidationError("the shape of an operand is a list of at most 8 sizes")
        operands = {k: tuple(_size(x) for x in v) for k, v in r["operands"].items()}
        output = tuple(_size(x) for x in r["output"])
        if r["coefficients"] not in {"real", "complex"} or not isinstance(r["precision"], (list, tuple)) or not r["precision"] or any(p not in PRECISIONS for p in r["precision"]):
            raise ValidationError(f'coefficients are "real" or "complex", precision a list from {", ".join(PRECISIONS)}')
        limits = r["limits"]
        if not isinstance(limits, Mapping) or set(limits) != set(_LIMITS) or any(type(v) is not int or not 1 <= v <= _LIMITS[k] for k, v in limits.items()):
            raise ValidationError(f"limits are whole numbers for {', '.join(_LIMITS)}")
        tree = parse_formula(r["formula"]) if isinstance(r["formula"], str) else None
        if tree is None:
            raise ValidationError("the formula must be text")
        t = Template(r["id"], r["version"], MappingProxyType(operands), output, tuple(r["parameters"]), tree, r["coefficients"], tuple(r["precision"]), MappingProxyType(dict(limits)), tuple(_expand(tree[3])))
        t._check()
        return t

    def _check(self) -> None:
        sizes = set().union(*(_names(x, "var") for v in self.operands.values() for x in v), set())
        plain = {x[1] for v in self.operands.values() for x in v if x[0] == "var"}
        if sizes - plain:
            raise ValidationError(f"no operand has the size {sorted(sizes - plain)[0]!r} as an axis of its own, so it cannot be found")
        out, free = self.tree[1], self.tree[2]
        taken = set(self.operands) | set(self.parameters) | plain
        if out in taken or len(free) != len(self.output) or set(free) & taken:
            raise ValidationError("the result needs its own name and one new position for each of its axes")
        if set().union(*(_names(x, "var") for x in self.output), set()) - plain:
            raise ValidationError("the shape of the result uses a size that no operand has")

        def visit(x: tuple, inside: set[str]) -> None:
            if x[0] == "ref":
                if x[1] not in self.operands or len(x[2]) != len(self.operands[x[1]]):
                    raise ValidationError(f"{x[1]!r} is no operand with {len(x[2])} axes")
                if set().union(*(_names(i, "var") for i in x[2]), set()) - inside - plain:
                    raise ValidationError(f"a position of {x[1]} uses a name that is not known there")
            elif x[0] == "par":
                if x[1] not in self.parameters:
                    raise ValidationError(f"{x[1]!r} is neither a parameter nor an entry of an operand")
            elif x[0] == "sum":
                if x[1] in inside | taken:
                    raise ValidationError(f"the running position {x[1]!r} is already used")
                if _names(x[2], "var") - plain:
                    raise ValidationError("the end of a sum may depend on sizes only")
                visit(x[3], inside | {x[1]})
            else:
                for y in _children(x):
                    visit(y, inside)
        visit(self.tree[3], set(free))
        if any(len({v for v, _ in p.loops}) != len(p.loops) for p in self.products):
            raise ValidationError("sums that are multiplied need different running positions")
        used = {e[0] for p in self.products for e in p.entries} | {n for p in self.products for n, _ in p.parameters}
        if set(names := [*self.operands, *self.parameters]) - used:
            raise ValidationError(f"{sorted(set(names) - used)[0]!r} is declared and never used")

    def to_dict(self) -> dict[str, Any]:
        return {"schema": SCHEMA, "id": self.id, "version": self.version, "operands": {k: [format_formula(x) for x in v] for k, v in self.operands.items()}, "output": [format_formula(x) for x in self.output],
                "parameters": list(self.parameters), "formula": format_formula(self.tree), "coefficients": self.coefficients, "precision": list(self.precision), "limits": dict(self.limits)}

    @cached_property
    def digest(self) -> str:
        """Identifies what the formula means. Limits and version are not part of it."""
        d = self.to_dict()
        return hashlib.sha256(json.dumps([d[k] for k in ("id", "operands", "output", "parameters", "formula", "coefficients")], sort_keys=True).encode()).hexdigest()

    def sizes(self, shapes: Mapping[str, Sequence[int]]) -> dict[str, int]:
        """The named sizes that belong to these shapes. Shapes that contradict the template raise an error."""
        if set(shapes) != set(self.operands):
            raise ValidationError(f"give {', '.join(self.operands)}")
        known: dict[str, int] = {}
        for name, axes in self.operands.items():
            shape = tuple(shapes[name])
            if len(shape) != len(axes) or any(type(n) is not int or n < 1 for n in shape):
                raise ValidationError(f"{name} needs {len(axes)} positive sizes")
            for a, n in zip(axes, shape):
                if a[0] == "var" and known.setdefault(a[1], n) != n:
                    raise ValidationError(f"size {a[1]} is {known[a[1]]} and {n}")
        for name, axes in self.operands.items():
            for a, n in zip(axes, shapes[name]):
                if _whole(a, known) != n:
                    raise ValidationError(f"{name} has size {n} where the template asks for {format_formula(a)} = {_whole(a, known)}")
        return known

    def shape(self, shapes: Mapping[str, Sequence[int]]) -> tuple[int, ...]:
        known = self.sizes(shapes)
        out = tuple(_whole(x, known) for x in self.output)
        if any(n < 1 for n in out):
            raise ValidationError("the result would have an empty axis")
        return out

    def plan(self, shapes: Mapping[str, Sequence[int]], positions: Sequence[Sequence[int]] | None = None, *, patterns: Mapping[str, Any] | None = None, seconds: float = 60.0,
             cancel: threading.Event | None = None, max_terms: int | None = None, max_bytes: int | None = None) -> "TemplatePlan":
        """Which products belong to which position of the result. ``positions=None`` means all of them.

        ``patterns`` gives for operands a Boolean array of the entries that may differ from zero; products with an entry outside are
        left out. Limits are checked before memory is taken; ``cancel`` and ``seconds`` are looked at after every piece of work.
        """
        known, shape = self.sizes(shapes), self.shape(shapes)
        limit = min(self.limits["max_terms"], max_terms or self.limits["max_terms"])
        room = min(self.limits["max_bytes"], max_bytes or self.limits["max_bytes"])
        if not 0 < seconds <= 86_400:
            raise ValidationError("seconds must be positive and at most a day")
        count = math.prod(shape) if positions is None else len(positions)
        if count > self.limits["max_positions"]:
            raise ResourceLimitExceeded(f"{count} positions, limit {self.limits['max_positions']}")
        if 8 * count * max(len(shape), 1) > room:
            raise ResourceLimitExceeded("the list of positions is larger than the memory limit")
        if positions is None:
            where = np.indices(shape, dtype=np.int64).reshape(len(shape), count).T
        else:
            where = np.array(positions if len(positions) else np.empty((0, len(shape))), dtype=object).reshape(len(positions), -1)
            if where.shape[1] != len(shape) or not all(type(x) is int or isinstance(x, np.integer) for x in where.reshape(-1)) or ((where < 0) | (where >= np.array(shape, object))).any():
                raise ValidationError(f"positions must lie inside the shape {shape}")
            where = where.astype(np.int64)
        masks = {}
        for name, m in (patterns or {}).items():
            m = np.asarray(m)
            if name not in self.operands or m.dtype != bool or m.shape != tuple(shapes[name]):
                raise ValidationError("a pattern is a Boolean array with the shape of its operand")
            masks[name] = m.reshape(-1)
        end, terms, used, groups = time.monotonic() + seconds, 0, 0, []
        for p in self.products:
            loops = [_whole(b, known) for _, b in p.loops]
            if any(n < 0 for n in loops):
                raise ValidationError("a sum has a negative end")
            runs, total = math.prod(loops), math.prod(loops) * count
            if not masks and terms + total > limit:
                raise ResourceLimitExceeded(f"{terms + total} products, limit {limit}")
            if total > 1 << 40:
                raise ResourceLimitExceeded("more than 2^40 products would have to be looked at")
            rows, cols = [], [[] for _ in p.entries]
            for at in range(0, total, 1 << 16):
                if cancel is not None and cancel.is_set():
                    raise ResourceLimitExceeded("planning was cancelled")
                if time.monotonic() > end:
                    raise ResourceLimitExceeded(f"planning took longer than {seconds} seconds")
                k = np.arange(at, min(at + (1 << 16), total), dtype=np.int64)
                row, rest = k // max(runs, 1), k % max(runs, 1)
                here: dict[str, Any] = {**known, **{v: where[row, a] for a, v in enumerate(self.tree[2])}}
                for (v, _), n in reversed(list(zip(p.loops, loops))):
                    here[v], rest = rest % n, rest // n
                keep, flat = np.ones(len(k), bool), []
                for name, places, _ in p.entries:
                    index = np.zeros(len(k), np.int64)
                    for a, (place, n) in enumerate(zip(places, shapes[name])):
                        x = np.broadcast_to(np.asarray(_whole(place, here), np.int64), len(k))
                        if ((x < 0) | (x >= n)).any():
                            raise ValidationError(f"the formula reads {name} outside its shape at axis {a}")
                        index = index * n + x
                    if name in masks:
                        keep &= masks[name][index]
                    flat.append(index)
                terms += int(keep.sum())
                used += int(keep.sum()) * 8 * (1 + len(flat))
                if terms > limit or used > room:
                    raise ResourceLimitExceeded(f"more than {limit} products" if terms > limit else f"the plan needs more than {room} bytes")
                rows.append(row[keep])
                for c, x in zip(cols, flat):
                    c.append(x[keep])
            join = lambda parts: np.concatenate(parts) if parts else np.zeros(0, np.int64)
            groups.append((p, join(rows), tuple(join(c) for c in cols)))
        return TemplatePlan(self.id, self.version, self.digest, {k: tuple(v) for k, v in shapes.items()}, shape, None if positions is None else where, count, tuple(groups), {k: np.packbits(m) for k, m in masks.items()})

    def evaluate(self, operands: Mapping[str, Any], parameters: Mapping[str, complex] | None = None, *, precision: str = "complex128", **limits: Any) -> np.ndarray:
        """The whole result, through a plan for all positions."""
        shapes = {k: np.shape(v) for k, v in operands.items()}
        return self.plan(shapes, **limits).evaluate(self, operands, parameters, precision=precision)


def _size(x: Any) -> tuple:
    if type(x) is int and x > 0:
        return ("int", x)
    if not isinstance(x, str):
        raise ValidationError("a size is a positive number or text such as \"m*p\"")
    p = _Parser(x)
    out = p.index()
    if p.peek() != "end":
        p.fail("the end of the size")
    return out


@dataclass(frozen=True)
class TemplatePlan:
    """Positions of all products, without any value. Made by :meth:`Template.plan`."""

    template: str
    version: str
    digest: str
    shapes: Mapping[str, tuple[int, ...]]
    shape: tuple[int, ...]
    positions: np.ndarray | None
    count: int
    groups: tuple = field(repr=False)
    patterns: Mapping[str, np.ndarray] = field(repr=False, default_factory=dict)

    @property
    def terms(self) -> int:
        return sum(len(rows) for _, rows, _ in self.groups)

    @property
    def bytes(self) -> int:
        return sum(rows.nbytes + sum(c.nbytes for c in cols) for _, rows, cols in self.groups)

    def fits(self, template: Template) -> None:
        """Raises an error unless the plan was made by this template: same id, same first number of the version, same formula."""
        if template.id != self.template or template.version.split(".")[0] != self.version.split(".")[0] or template.digest != self.digest:
            raise VerificationError(f"the plan belongs to {self.template} {self.version}, not to {template.id} {template.version}; make a new plan")

    def evaluate(self, template: Template, operands: Mapping[str, Any], parameters: Mapping[str, complex] | None = None, *, precision: str = "complex128") -> np.ndarray:
        """Values at the planned positions, or the whole array. Entries outside a pattern must be zero."""
        self.fits(template)
        if precision not in template.precision:
            raise ValidationError(f"{template.id} supports {', '.join(template.precision)}")
        kind, given = PRECISIONS[precision], dict(parameters or {})
        if set(operands) != set(self.shapes) or set(given) != set(template.parameters):
            raise ValidationError(f"give operands {', '.join(self.shapes)} and parameters {', '.join(template.parameters) or '(none)'}")
        flat = {}
        for name, x in operands.items():
            x = np.asarray(x)
            if x.shape != self.shapes[name] or x.dtype.kind not in "iufcb" or not np.isfinite(x).all():
                raise ValidationError(f"{name} must hold finite numbers in the shape {self.shapes[name]}")
            if np.iscomplexobj(x) and (kind is np.float64 or template.coefficients == "real") and np.any(x.imag):
                raise ValidationError(f"{name} has imaginary parts, but this calculation is real")
            flat[name] = (x.real if kind is np.float64 else x).astype(kind).reshape(-1)
            if name in self.patterns and np.any(flat[name][np.unpackbits(self.patterns[name], count=flat[name].size) == 0]):
                raise VerificationError(f"{name} has entries outside the pattern of the plan")
        for n, v in given.items():
            if not np.isfinite(complex(v)) or complex(v).imag and (kind is np.float64 or template.coefficients == "real"):
                raise ValidationError(f"parameter {n} must be a finite {'real ' if kind is np.float64 or template.coefficients == 'real' else ''}number")
        out = np.zeros(self.count, kind)
        for p, rows, cols in self.groups:
            c = complex(p.factor)
            for n, conj in p.parameters:
                c *= complex(given[n]).conjugate() if conj else complex(given[n])
            v = np.full(len(rows), c if kind is not np.float64 else c.real, kind)
            for (name, _, conj), at in zip(p.entries, cols):
                v = v * (flat[name][at].conj() if conj else flat[name][at])
            if kind is np.float64:
                out += np.bincount(rows, v, self.count)
            else:
                out += np.bincount(rows, v.real, self.count) + 1j * np.bincount(rows, v.imag, self.count)
        return out.reshape(self.shape) if self.positions is None else out

    # storage: data only, checked when read
    def to_bytes(self) -> bytes:
        pack = lambda a: base64.b64encode(np.asarray(a, "<i8").tobytes()).decode()
        body = {"schema": PLAN_SCHEMA, "template": self.template, "version": self.version, "digest": self.digest, "shapes": {k: list(v) for k, v in self.shapes.items()}, "count": self.count,
                "positions": None if self.positions is None else pack(self.positions), "groups": [[pack(rows), [pack(c) for c in cols]] for _, rows, cols in self.groups],
                "patterns": {k: base64.b64encode(v.tobytes()).decode() for k, v in self.patterns.items()}}
        text = json.dumps(body, sort_keys=True, separators=(",", ":"))
        return json.dumps({"sha256": hashlib.sha256(text.encode()).hexdigest(), "plan": text}).encode()

    @staticmethod
    def from_bytes(data: bytes, template: Template, *, max_bytes: int = 1 << 28) -> "TemplatePlan":
        """Read a plan for this template. Damage, another version and positions outside the shapes raise an error."""
        if len(data) > max_bytes:
            raise ResourceLimitExceeded(f"the plan is larger than {max_bytes} bytes")
        try:
            outer = json.loads(data)
            if hashlib.sha256(outer["plan"].encode()).hexdigest() != outer["sha256"]:
                raise VerificationError("the stored plan is damaged")
            b = json.loads(outer["plan"])
            if b["schema"] != PLAN_SCHEMA:
                raise ValidationError("unknown plan schema")
            shapes = {k: tuple(map(int, v)) for k, v in b["shapes"].items()}
            TemplatePlan(b["template"], b["version"], b["digest"], shapes, (), None, 0, ()).fits(template)
            read = lambda t: np.frombuffer(base64.b64decode(t, validate=True), "<i8").astype(np.int64)
            shape, count = template.shape(shapes), b["count"]
            where = None if b["positions"] is None else read(b["positions"]).reshape(count, len(shape))
            groups = tuple((p, read(g[0]), tuple(read(c) for c in g[1])) for p, g in zip(template.products, b["groups"], strict=True))
            for p, rows, cols in groups:
                if len(cols) != len(p.entries) or any(len(c) != len(rows) for c in cols) or len(rows) and not 0 <= rows.min() <= rows.max() < count:
                    raise ValidationError("the stored plan does not fit its template")
                for (name, _, _), c in zip(p.entries, cols):
                    if len(c) and not 0 <= c.min() <= c.max() < math.prod(shapes[name]):
                        raise ValidationError("the stored plan reads outside an operand")
            patterns = {k: np.frombuffer(base64.b64decode(v, validate=True), np.uint8) for k, v in b["patterns"].items()}
            if (where is None and count != math.prod(shape)) or any(k not in shapes or len(v) != (math.prod(shapes[k]) + 7) // 8 for k, v in patterns.items()):
                raise ValidationError("the stored plan does not fit its shapes")
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            if isinstance(exc, ValidationError):
                raise
            raise ValidationError("this is not a stored plan") from exc
        return TemplatePlan(b["template"], b["version"], b["digest"], shapes, shape, where, count, groups, patterns)


# ------------------------------------------------------------------ registry
_COMMON = {"schema": SCHEMA, "version": "1.0", "parameters": [], "coefficients": "complex", "precision": ["complex128", "complex64", "float64"], "limits": {"max_terms": 1 << 24, "max_bytes": 1 << 30, "max_positions": 1 << 22}}
_BUILT_IN = [
    {"id": "matmul", "operands": {"A": ["m", "n"], "B": ["n", "p"]}, "output": ["m", "p"], "formula": "C[i,j] = sum(k<n; A[i,k]*B[k,j])"},
    {"id": "matvec", "operands": {"A": ["m", "n"], "x": ["n"]}, "output": ["m"], "formula": "y[i] = sum(k<n; A[i,k]*x[k])"},
    {"id": "kron", "operands": {"A": ["m", "n"], "B": ["p", "q"]}, "output": ["m*p", "n*q"], "formula": "C[i,j] = A[i//p,j//q]*B[i%p,j%q]"},
    {"id": "adjoint", "operands": {"A": ["m", "n"]}, "output": ["n", "m"], "formula": "C[i,j] = conj(A[j,i])"},
    {"id": "axpby", "operands": {"A": ["m", "n"], "B": ["m", "n"]}, "output": ["m", "n"], "parameters": ["a", "b"], "formula": "C[i,j] = a*A[i,j] + b*B[i,j]"},
    {"id": "conjugation", "operands": {"U": ["m", "n"], "A": ["n", "n"]}, "output": ["m", "m"], "formula": "C[i,j] = sum(k<n; sum(l<n; U[i,k]*A[k,l]*conj(U[j,l])))"},
    {"id": "commutator", "operands": {"A": ["n", "n"], "B": ["n", "n"]}, "output": ["n", "n"], "formula": "C[i,j] = sum(k<n; A[i,k]*B[k,j] - B[i,k]*A[k,j])"},
    {"id": "circulant", "operands": {"c": ["n"], "x": ["n"]}, "output": ["n"], "formula": "y[i] = sum(k<n; c[(i - k)%n]*x[k])"},
    {"id": "expectation", "operands": {"A": ["n", "n"], "x": ["n"]}, "output": [], "formula": "e[] = sum(i<n; sum(j<n; conj(x[i])*A[i,j]*x[j]))"},
]


class TemplateRegistry(Mapping):
    """Templates by name. The registry cannot be changed; ``digest`` identifies its content."""

    def __init__(self, templates: Iterable[Template]):
        found: dict[str, Template] = {}
        for t in templates:
            if not isinstance(t, Template) or t.id in found:
                raise ValidationError("a registry holds each template once")
            found[t.id] = t
        object.__setattr__(self, "_items", MappingProxyType(found))

    def __setattr__(self, name: str, value: Any) -> None:
        raise ValidationError("a registry is read-only; build a new one")

    def __getitem__(self, name: str) -> Template:
        return self._items[name]

    def __iter__(self):
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    @property
    def digest(self) -> str:
        return hashlib.sha256(json.dumps([[k, t.version, t.digest] for k, t in sorted(self._items.items())]).encode()).hexdigest()

    def to_json(self) -> str:
        return json.dumps({"schema": "sansqrit.template-registry/1", "sha256": self.digest, "templates": [t.to_dict() for t in self._items.values()]}, indent=1)

    @staticmethod
    def from_json(text: str) -> "TemplateRegistry":
        if not isinstance(text, str) or len(text) > 1 << 22:
            raise ResourceLimitExceeded("a registry is text of at most 4 MiB")
        try:
            d = json.loads(text)
        except (ValueError, RecursionError) as exc:
            raise ValidationError("a registry is a JSON document") from exc
        if not isinstance(d, dict) or set(d) != {"schema", "sha256", "templates"} or d["schema"] != "sansqrit.template-registry/1" or not isinstance(d["templates"], list):
            raise ValidationError("this is not a template registry")
        r = TemplateRegistry(Template.from_dict(x) for x in d["templates"])
        if r.digest != d["sha256"]:
            raise VerificationError("the registry does not match its checksum")
        return r


@lru_cache(maxsize=1)
def registry() -> TemplateRegistry:
    """The built-in templates."""
    return TemplateRegistry(Template.from_dict({**_COMMON, **t}) for t in _BUILT_IN)


__all__ = ["parse_formula", "format_formula", "Template", "TemplatePlan", "TemplateRegistry", "registry"]
