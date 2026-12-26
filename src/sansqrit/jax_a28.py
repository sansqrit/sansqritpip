"""Circuits as JAX functions, in two forms, and a report of the transformations each form supports.

``jax_model`` calculates with JAX itself, so every transformation works. ``jax_callback`` calls Sansqrit's own simulator and gives
JAX the derivative by a rule: ``vjp`` for reverse derivatives (training) or ``jvp`` for forward ones; JAX allows one of the two.
Importing this module requires JAX (``pip install sansqrit[jax]``).
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

from .autodiff_a28 import _z, pullback
from .errors import FeatureNotAvailableError, ValidationError
from .learn_a24 import _GATES, Model

try:
    import jax
    import jax.numpy as jnp
except ImportError as exc:  # pragma: no cover - exercised only without JAX
    raise FeatureNotAvailableError("The JAX functions need JAX. Install with: pip install sansqrit[jax]") from exc


def _check(model, w, x):
    if jnp.shape(w) != (model.n_weights,) or jnp.ndim(x) not in (1, 2) or jnp.shape(x)[-1] != model.n_features:
        raise ValidationError(f"need {model.n_weights} weights, and one row or a list of rows with {model.n_features} features")


def jax_model(model: Model, *, qubits: Sequence[int] | None = None) -> Callable:
    """f(weights, x) with <Z> of each named qubit, for one row or many. Precision follows the inputs (JAX uses 32 bits unless told otherwise)."""
    z = _z(model, range(model.n_qubits) if qubits is None else qubits)

    def f(w, x):
        _check(model, w, x)
        w, x = jnp.asarray(w), jnp.asarray(x)
        real = jnp.result_type(w, x, jnp.float32)
        rows = jnp.atleast_2d(x).astype(real)
        kind = jnp.result_type(real, jnp.complex64)
        s = jnp.zeros((rows.shape[0], 1 << model.n_qubits), kind).at[:, 0].set(1)
        for t, (source, phase, square) in zip(model.turns, model._acts):
            phase = jnp.asarray(phase, kind)
            if t.gate not in _GATES:
                s = phase * s[:, source]
                continue
            a = t.offset + (w[t.bias] if t.bias is not None else 0)
            if t.feature is not None:
                a = a + (1 if t.scale is None else w[t.scale]) * rows[:, t.feature]
            a = jnp.broadcast_to(jnp.asarray(a, real), rows.shape[:1])[:, None] / 2
            s = s + (jnp.cos(a) - 1) * jnp.asarray(square, real) * s - 1j * jnp.sin(a) * phase * s[:, source]
        out = (s.real ** 2 + s.imag ** 2) @ jnp.asarray(z.T, real)
        return out if x.ndim == 2 else out[0]
    return f


def jax_callback(model: Model, *, qubits: Sequence[int] | None = None, rule: str = "vjp") -> Callable:
    """The same function calculated by Sansqrit's simulator on the CPU, with ``jax.custom_vjp`` or ``jax.custom_jvp``."""
    if rule not in ("vjp", "jvp"):
        raise ValidationError("rule is vjp or jvp")
    z = _z(model, range(model.n_qubits) if qubits is None else qubits)
    n = len(z)

    def rows(function, *shapes):
        """Run a function of single rows over all leading axes that vmap adds."""
        def run(*arrays):
            arrays = [np.asarray(a, dtype=float) for a in arrays]
            lead = np.broadcast_shapes(*(a.shape[:a.ndim - 1] for a in arrays))
            flat = [np.broadcast_to(a, lead + a.shape[-1:]).reshape(-1, a.shape[-1]) for a in arrays]
            outs = [function(*row) for row in zip(*flat)]
            return tuple(np.array([o[k] for o in outs]).reshape(*lead, size) for k, size in enumerate(shapes))
        return run

    def value(w, x):
        return (np.abs(model.states(x[None], w)[0]) ** 2 @ z.T,)

    def back(w, x, g):
        s = model.states(x[None], w)
        by_w, by_x = pullback(model, x[None], w, (g @ z)[None] * s, final=s)
        return by_w, by_x[0]

    def forward(w, x, dw, dx):
        s = model.states(np.tile(x, (n, 1)), w)
        slope = []
        for k in range(n):  # one reverse pass per output, then the product with the direction
            by_w, by_x = pullback(model, x[None], w, z[k][None] * s[:1], final=s[:1])
            slope.append(by_w @ dw + by_x[0] @ dx)
        return np.abs(s[0]) ** 2 @ z.T, np.array(slope)

    def call(function, shapes, *arrays):
        real = jnp.result_type(*arrays, jnp.float32)
        run = rows(function, *shapes)
        return jax.pure_callback(lambda *a: tuple(o.astype(real) for o in run(*a)), tuple(jax.ShapeDtypeStruct((k,), real) for k in shapes), *arrays, vmap_method="broadcast_all")

    if rule == "vjp":
        one = jax.custom_vjp(lambda w, x: call(value, (n,), w, x)[0])

        def pull(kept, g):
            w, x = kept
            by_w, by_x = call(back, (model.n_weights, model.n_features), w, x, g)
            return by_w.astype(w.dtype), by_x.astype(x.dtype)
        one.defvjp(lambda w, x: (one(w, x), (w, x)), pull)
    else:
        one = jax.custom_jvp(lambda w, x: call(value, (n,), w, x)[0])

        @one.defjvp
        def push(at, along):
            return call(forward, (n, n), *at, *along)

    def f(w, x):
        _check(model, w, x)
        w, x = jnp.asarray(w), jnp.asarray(x)
        real = jnp.result_type(w, x, jnp.float32)
        w, x = w.astype(real), x.astype(real)
        return jax.vmap(one, (None, 0))(w, x) if x.ndim == 2 else one(w, x)
    return f


def transformations(f: Callable, w, x) -> dict[str, dict[str, Any]]:
    """Try each JAX transformation on ``f`` and say if it works; a refusal carries JAX's own reason."""
    w, x = jnp.asarray(w), jnp.atleast_2d(jnp.asarray(x))
    total = lambda v: f(v, x).sum()
    tries = {"eager": lambda: f(w, x), "jit": lambda: jax.jit(f)(w, x), "vmap over rows": lambda: jax.vmap(f, (None, 0))(w, x), "vmap over weights": lambda: jax.vmap(f, (0, None))(jnp.stack([w, w]), x)[0],
             "grad": lambda: jax.grad(total)(w), "jvp": lambda: jax.jvp(total, (w,), (jnp.ones_like(w),))[1], "jit of grad": lambda: jax.jit(jax.grad(total))(w), "hessian": lambda: jax.hessian(total)(w)}
    out = {}
    for name, run in tries.items():
        try:
            out[name] = {"works": True, "value": np.asarray(jax.block_until_ready(run()))}
        except Exception as e:  # JAX raises TypeError, ValueError or its own errors, depending on the transformation
            out[name] = {"works": False, "reason": f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"[:300]}
    return out


__all__ = ["jax_model", "jax_callback", "transformations"]
