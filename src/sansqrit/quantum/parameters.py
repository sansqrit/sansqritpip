"""Symbolic circuit parameters (register V2-016, V2-017, V2-018, CMP-078).

Expressions are small trees (no ``eval``): constants, symbols, + - * /, unary
minus, integer/real powers and sin, cos, tan, exp, log, sqrt. They bind,
serialise to JSON, parse from text with a restricted AST walker, and
differentiate symbolically (used by the parameter-shift chain rule).
"""
from __future__ import annotations

import ast
import itertools
import math
from typing import Any, Iterable, Mapping, Union

from ..errors import UnboundParameterError, ValidationError

Number = Union[int, float]
_FUNCS = {"sin": math.sin, "cos": math.cos, "tan": math.tan, "exp": math.exp, "log": math.log, "sqrt": math.sqrt}
_uid = itertools.count()


class ParameterExpression:
    """Base class for symbolic expressions."""

    op: str = "expr"

    # -------------------------------------------------------------- algebra
    def __add__(self, other: Any) -> "ParameterExpression": return _Bin("+", self, _wrap(other))
    def __radd__(self, other: Any) -> "ParameterExpression": return _Bin("+", _wrap(other), self)
    def __sub__(self, other: Any) -> "ParameterExpression": return _Bin("-", self, _wrap(other))
    def __rsub__(self, other: Any) -> "ParameterExpression": return _Bin("-", _wrap(other), self)
    def __mul__(self, other: Any) -> "ParameterExpression": return _Bin("*", self, _wrap(other))
    def __rmul__(self, other: Any) -> "ParameterExpression": return _Bin("*", _wrap(other), self)
    def __truediv__(self, other: Any) -> "ParameterExpression": return _Bin("/", self, _wrap(other))
    def __rtruediv__(self, other: Any) -> "ParameterExpression": return _Bin("/", _wrap(other), self)
    def __pow__(self, other: Any) -> "ParameterExpression": return _Bin("**", self, _wrap(other))
    def __neg__(self) -> "ParameterExpression": return _Bin("*", _Const(-1.0), self)
    def __pos__(self) -> "ParameterExpression": return self

    # ----------------------------------------------------------- interface
    @property
    def parameters(self) -> set["Parameter"]:
        raise NotImplementedError

    def evaluate(self, values: Mapping["Parameter", float] | None = None) -> float:
        raise NotImplementedError

    def bind(self, values: Mapping["Parameter", float]) -> "ParameterExpression | float":
        """Substitute known values; returns a float once no symbols remain."""
        expr = self._subst(values)
        if not expr.parameters:
            return expr.evaluate({})
        return expr

    def _subst(self, values: Mapping["Parameter", float]) -> "ParameterExpression":
        raise NotImplementedError

    def diff(self, p: "Parameter") -> "ParameterExpression":
        raise NotImplementedError

    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError

    def __float__(self) -> float:
        if self.parameters:
            raise UnboundParameterError(f"expression {self} has unbound parameters {sorted(p.name for p in self.parameters)}")
        return self.evaluate({})

    def is_bound(self) -> bool:
        return not self.parameters

    # NumPy calls these methods for arrays that hold expressions, so np.sin(w) works for them
    def sin(self) -> "ParameterExpression": return sin(self)
    def cos(self) -> "ParameterExpression": return cos(self)
    def tan(self) -> "ParameterExpression": return tan(self)
    def exp(self) -> "ParameterExpression": return exp(self)
    def log(self) -> "ParameterExpression": return log(self)
    def sqrt(self) -> "ParameterExpression": return sqrt(self)


class Parameter(ParameterExpression):
    """A named symbol. Two Parameters with the same name are distinct unless they share ``uid``."""

    op = "sym"

    def __init__(self, name: str, *, uid: int | None = None, bounds: tuple[float, float] | None = None) -> None:
        if not name or not name.replace("_", "").replace("[", "").replace("]", "").isalnum():
            raise ValidationError(f"invalid parameter name {name!r}")
        self.name = name
        self.uid = next(_uid) if uid is None else int(uid)
        self.bounds = bounds

    def __hash__(self) -> int:
        return hash(("Parameter", self.name, self.uid))

    def __eq__(self, other: object) -> bool:  # type: ignore[override]
        return isinstance(other, Parameter) and other.name == self.name and other.uid == self.uid

    def __repr__(self) -> str:
        return self.name

    @property
    def parameters(self) -> set["Parameter"]:
        return {self}

    def evaluate(self, values: Mapping["Parameter", float] | None = None) -> float:
        values = values or {}
        if self in values:
            v = float(values[self])
            if self.bounds and not (self.bounds[0] <= v <= self.bounds[1]):
                raise ValidationError(f"value {v} for {self.name} outside domain {self.bounds}")
            return v
        raise UnboundParameterError(f"parameter {self.name!r} is unbound")

    def _subst(self, values: Mapping["Parameter", float]) -> ParameterExpression:
        if self in values:
            return _Const(float(values[self]))
        return self

    def diff(self, p: "Parameter") -> ParameterExpression:
        return _Const(1.0 if p == self else 0.0)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"op": "sym", "name": self.name, "uid": self.uid}
        if self.bounds:
            d["bounds"] = list(self.bounds)
        return d


class ParameterVector:
    """Indexed family of parameters ``theta[0] ... theta[n-1]`` (V2-018)."""

    def __init__(self, name: str, length: int) -> None:
        self.name = name
        self._params = [Parameter(f"{name}[{i}]") for i in range(int(length))]

    def __len__(self) -> int:
        return len(self._params)

    def __getitem__(self, i: int | slice):
        return self._params[i]

    def __iter__(self):
        return iter(self._params)

    @property
    def params(self) -> list[Parameter]:
        return list(self._params)


class _Const(ParameterExpression):
    op = "const"

    def __init__(self, value: float) -> None:
        self.value = float(value)

    @property
    def parameters(self) -> set[Parameter]:
        return set()

    def evaluate(self, values=None) -> float:
        return self.value

    def _subst(self, values) -> ParameterExpression:
        return self

    def diff(self, p) -> ParameterExpression:
        return _Const(0.0)

    def to_dict(self) -> dict[str, Any]:
        return {"op": "const", "value": self.value}

    def __repr__(self) -> str:
        return repr(self.value)


class _Bin(ParameterExpression):
    def __init__(self, op: str, a: ParameterExpression, b: ParameterExpression) -> None:
        self.op, self.a, self.b = op, a, b

    @property
    def parameters(self) -> set[Parameter]:
        return self.a.parameters | self.b.parameters

    def evaluate(self, values=None) -> float:
        x, y = self.a.evaluate(values), self.b.evaluate(values)
        if self.op == "+": return x + y
        if self.op == "-": return x - y
        if self.op == "*": return x * y
        if self.op == "/":
            if y == 0:
                raise ValidationError("division by zero in parameter expression")
            return x / y
        return x ** y

    def _subst(self, values) -> ParameterExpression:
        return _simplify(_Bin(self.op, self.a._subst(values), self.b._subst(values)))

    def diff(self, p) -> ParameterExpression:
        a, b, da, db = self.a, self.b, self.a.diff(p), self.b.diff(p)
        if self.op == "+": return _simplify(_Bin("+", da, db))
        if self.op == "-": return _simplify(_Bin("-", da, db))
        if self.op == "*": return _simplify(_Bin("+", _simplify(_Bin("*", da, b)), _simplify(_Bin("*", a, db))))
        if self.op == "/":
            return _simplify(_Bin("/", _simplify(_Bin("-", _simplify(_Bin("*", da, b)), _simplify(_Bin("*", a, db)))),
                                  _Bin("*", b, b)))
        if b.parameters:
            # d(a^b) = a^b (db ln a + b da / a)
            return _simplify(_Bin("*", self, _Bin("+", _Bin("*", db, _Fn("log", a)), _Bin("/", _Bin("*", b, da), a))))
        return _simplify(_Bin("*", _Bin("*", b, _Bin("**", a, _Const(b.evaluate({}) - 1.0))), da))

    def to_dict(self) -> dict[str, Any]:
        return {"op": self.op, "args": [self.a.to_dict(), self.b.to_dict()]}

    def __repr__(self) -> str:
        return f"({self.a!r} {self.op} {self.b!r})"


class _Fn(ParameterExpression):
    def __init__(self, fn: str, a: ParameterExpression) -> None:
        if fn not in _FUNCS:
            raise ValidationError(f"function {fn!r} not allowed in parameter expressions")
        self.op, self.a = fn, a

    @property
    def parameters(self) -> set[Parameter]:
        return self.a.parameters

    def evaluate(self, values=None) -> float:
        return _FUNCS[self.op](self.a.evaluate(values))

    def _subst(self, values) -> ParameterExpression:
        return _simplify(_Fn(self.op, self.a._subst(values)))

    def diff(self, p) -> ParameterExpression:
        a, da = self.a, self.a.diff(p)
        d = {
            "sin": lambda: _Fn("cos", a),
            "cos": lambda: _Bin("*", _Const(-1.0), _Fn("sin", a)),
            "tan": lambda: _Bin("/", _Const(1.0), _Bin("*", _Fn("cos", a), _Fn("cos", a))),
            "exp": lambda: _Fn("exp", a),
            "log": lambda: _Bin("/", _Const(1.0), a),
            "sqrt": lambda: _Bin("/", _Const(0.5), _Fn("sqrt", a)),
        }[self.op]()
        return _simplify(_Bin("*", d, da))

    def to_dict(self) -> dict[str, Any]:
        return {"op": self.op, "args": [self.a.to_dict()]}

    def __repr__(self) -> str:
        return f"{self.op}({self.a!r})"


def _wrap(x: Any) -> ParameterExpression:
    if isinstance(x, ParameterExpression):
        return x
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return _Const(float(x))
    raise ValidationError(f"cannot use {type(x).__name__} in a parameter expression")


def _simplify(e: ParameterExpression) -> ParameterExpression:
    if isinstance(e, _Bin) and not e.parameters:
        return _Const(e.evaluate({}))
    if isinstance(e, _Fn) and not e.parameters:
        return _Const(e.evaluate({}))
    if isinstance(e, _Bin):
        a, b = e.a, e.b
        if e.op == "*" and (_is_const(a, 0) or _is_const(b, 0)):
            return _Const(0.0)
        if e.op == "*" and _is_const(a, 1):
            return b
        if e.op in {"*", "/"} and _is_const(b, 1):
            return a
        if e.op == "+" and _is_const(a, 0):
            return b
        if e.op in {"+", "-"} and _is_const(b, 0):
            return a
    return e


def _is_const(e: ParameterExpression, v: float) -> bool:
    return isinstance(e, _Const) and e.value == v


def sin(x: Any) -> ParameterExpression | float:
    return _Fn("sin", x) if isinstance(x, ParameterExpression) else math.sin(x)


def cos(x: Any) -> ParameterExpression | float:
    return _Fn("cos", x) if isinstance(x, ParameterExpression) else math.cos(x)


def tan(x: Any) -> ParameterExpression | float:
    return _Fn("tan", x) if isinstance(x, ParameterExpression) else math.tan(x)


def log(x: Any) -> ParameterExpression | float:
    return _Fn("log", x) if isinstance(x, ParameterExpression) else math.log(x)


def exp(x: Any) -> ParameterExpression | float:
    return _Fn("exp", x) if isinstance(x, ParameterExpression) else math.exp(x)


def sqrt(x: Any) -> ParameterExpression | float:
    return _Fn("sqrt", x) if isinstance(x, ParameterExpression) else math.sqrt(x)


def expression_from_dict(d: Mapping[str, Any], symbols: dict[tuple[str, int], Parameter] | None = None) -> ParameterExpression:
    """Rebuild an expression from :meth:`ParameterExpression.to_dict` output, sharing symbol identity."""
    symbols = symbols if symbols is not None else {}
    op = d["op"]
    if op == "const":
        return _Const(d["value"])
    if op == "sym":
        key = (d["name"], int(d["uid"]))
        if key not in symbols:
            b = d.get("bounds")
            symbols[key] = Parameter(d["name"], uid=key[1], bounds=tuple(b) if b else None)
        return symbols[key]
    args = [expression_from_dict(a, symbols) for a in d["args"]]
    if op in _FUNCS:
        return _Fn(op, args[0])
    if op in {"+", "-", "*", "/", "**"}:
        return _Bin(op, args[0], args[1])
    raise ValidationError(f"unknown expression op {op!r}")


def parse_expression(text: str, symbols: Mapping[str, Parameter] | None = None, *,
                     allow_new_symbols: bool = True) -> ParameterExpression | float:
    """Parse ``"2*theta + pi/4"`` safely (restricted AST, no eval).

    With ``allow_new_symbols=False`` every name must already be in ``symbols`` (used by the QASM importer,
    where a parameter has to be declared with ``input``).
    """
    symbols = dict(symbols or {})
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValidationError(f"cannot parse expression {text!r}: {exc}") from exc

    def walk(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id == "pi":
                return math.pi
            if node.id == "e":
                return math.e
            if node.id not in symbols:
                if node.id.startswith("_") or not allow_new_symbols:
                    raise ValidationError(f"unknown name {node.id!r} in expression {text!r}", code="SQ-246",
                                          remediation="Declare parameters first (OpenQASM 3: 'input float theta;').")
                symbols[node.id] = Parameter(node.id)
            return symbols[node.id]
        if isinstance(node, ast.BinOp):
            a, b = walk(node.left), walk(node.right)
            ops = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "**"}
            op = ops.get(type(node.op))
            if op is None:
                raise ValidationError(f"operator {type(node.op).__name__} not allowed")
            if not isinstance(a, ParameterExpression) and not isinstance(b, ParameterExpression):
                return _Bin(op, _Const(a), _Const(b)).evaluate({})
            return _Bin(op, _wrap(a), _wrap(b))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = walk(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and len(node.args) == 1 and not node.keywords:
            v = walk(node.args[0])
            return _Fn(node.func.id, v) if isinstance(v, ParameterExpression) else _FUNCS[node.func.id](v)
        raise ValidationError(f"expression element {type(node).__name__} not allowed in {text!r}")

    return walk(tree)


def free_parameters(values: Iterable[Any]) -> set[Parameter]:
    out: set[Parameter] = set()
    for v in values:
        if isinstance(v, ParameterExpression):
            out |= v.parameters
    return out
