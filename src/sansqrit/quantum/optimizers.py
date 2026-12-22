"""Classical optimisers for variational loops (register V2-029, V2-030, QML-020).

Deterministic, seeded implementations of gradient descent, Adam and SPSA
whose full state can be checkpointed and resumed, plus a thin wrapper over
``scipy.optimize.minimize`` (COBYLA, Nelder-Mead, L-BFGS-B, BFGS, Powell).
A resumed run reproduces an unbroken seeded run exactly.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from ..errors import ValidationError

SCIPY_METHODS = {"COBYLA", "Nelder-Mead", "L-BFGS-B", "BFGS", "Powell", "SLSQP", "trust-constr"}
BUILTIN_METHODS = {"adam", "gradient_descent", "spsa"}


@dataclass
class OptimizerResult:
    x: np.ndarray
    fun: float
    nit: int
    nfev: int
    history: list[float] = field(default_factory=list)
    method: str = ""
    success: bool = True
    message: str = ""
    state: dict[str, Any] = field(default_factory=dict)


@dataclass
class OptimizerState:
    """Serializable optimiser state for checkpoint and resume."""

    method: str
    x: list[float]
    iteration: int = 0
    m: list[float] | None = None
    v: list[float] | None = None
    rng_state: dict[str, Any] | None = None
    history: list[float] = field(default_factory=list)
    nfev: int = 0

    def to_json(self) -> str:
        return json.dumps(self.__dict__)

    @classmethod
    def from_json(cls, text: str) -> "OptimizerState":
        return cls(**json.loads(text))


def minimize(fun: Callable[[np.ndarray], float], x0: Any, *, method: str = "COBYLA",
             jac: Callable[[np.ndarray], np.ndarray] | None = None, maxiter: int = 200,
             learning_rate: float = 0.1, seed: int | None = None, tol: float = 1e-8,
             state: OptimizerState | None = None, callback: Callable[[int, np.ndarray, float], None] | None = None,
             spsa_c: float = 0.1) -> OptimizerResult:
    """Minimise ``fun``. Built-in methods accept ``state`` to resume from a checkpoint."""
    x0 = np.asarray(x0, dtype=float)
    if method in SCIPY_METHODS:
        from scipy import optimize
        hist: list[float] = []

        def f(x: np.ndarray) -> float:
            v = float(fun(x))
            hist.append(v)
            return v
        opts: dict[str, Any] = {"maxiter": maxiter}
        res = optimize.minimize(f, x0, method=method, jac=jac if method in {"L-BFGS-B", "BFGS", "SLSQP", "trust-constr"} else None,
                                tol=tol, options=opts)
        return OptimizerResult(np.asarray(res.x), float(res.fun), int(getattr(res, "nit", len(hist))), int(res.nfev),
                               hist, method, bool(res.success), str(res.message))
    if method not in BUILTIN_METHODS:
        raise ValidationError(f"unknown optimiser {method!r}; choose from {sorted(SCIPY_METHODS | BUILTIN_METHODS)}")
    if method in {"adam", "gradient_descent"} and jac is None:
        raise ValidationError(f"{method} needs jac=gradient function (e.g. parameter-shift)")
    if isinstance(state, dict):  # OptimizerResult.state is a plain dict so it can be saved as JSON
        state = OptimizerState(**state)
    st = state or OptimizerState(method, x0.tolist())
    if st.method != method:
        raise ValidationError(f"checkpoint is for {st.method}, not {method}")
    x = np.array(st.x, dtype=float)
    rng = np.random.default_rng(seed)
    if st.rng_state is not None:
        rng.bit_generator.state = st.rng_state
    m = np.array(st.m) if st.m is not None else np.zeros_like(x)
    v = np.array(st.v) if st.v is not None else np.zeros_like(x)
    b1, b2, eps = 0.9, 0.999, 1e-8
    history = list(st.history)
    nfev = st.nfev
    it = st.iteration
    while it < maxiter:
        it += 1
        if method == "spsa":
            a_k = learning_rate / (it ** 0.602)
            c_k = spsa_c / (it ** 0.101)
            delta = rng.choice([-1.0, 1.0], size=x.size)
            g = (fun(x + c_k * delta) - fun(x - c_k * delta)) / (2 * c_k) * delta
            nfev += 2
            x = x - a_k * g
        else:
            g = np.asarray(jac(x), dtype=float)  # type: ignore[misc]
            if method == "adam":
                m = b1 * m + (1 - b1) * g
                v = b2 * v + (1 - b2) * g * g
                mh = m / (1 - b1 ** it)
                vh = v / (1 - b2 ** it)
                x = x - learning_rate * mh / (np.sqrt(vh) + eps)
            else:
                x = x - learning_rate * g
        val = float(fun(x))
        nfev += 1
        history.append(val)
        if callback:
            callback(it, x, val)
        if method != "spsa" and len(history) > 1 and abs(history[-2] - history[-1]) < tol and np.linalg.norm(g) < 1e-6:
            break
    new_state = OptimizerState(method, x.tolist(), it, m.tolist(), v.tolist(), rng.bit_generator.state, history, nfev)
    return OptimizerResult(x, float(fun(x)), it, nfev + 1, history, method, True, "max iterations or converged",
                           state=new_state.__dict__)
