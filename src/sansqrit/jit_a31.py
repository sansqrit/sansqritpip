"""Whole calculations compiled with JAX: a circuit, its derivative, and a complete training loop as one compiled function.

    f = jax_energy(circuit, observable)          # a JAX function of the angles; measurements and conditions inside are allowed
    t = compile_training(circuit, observable, steps=100, rate=0.1)
    t.compiled(start); t.eager(start)            # the same numbers, once compiled and once step by step with NumPy
    kernel_study()                               # from how many calls compiling pays, for each size, 32 and 64 bits

Compiling takes seconds, so it only pays for many calls or steps. ``training_study`` and ``kernel_study`` measure that instead of
promising it. JAX is needed only when a function is called: ``pip install sansqrit[jax]``.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR
from .quantum.parameters import Parameter, ParameterExpression


def _jax() -> tuple[Any, Any]:
    try:
        import jax
        import jax.numpy as jnp
        return jax, jnp
    except ImportError as exc:
        raise FeatureNotAvailableError("compiled calculations need JAX. Install with: pip install sansqrit[jax]") from exc


def _precise(jax: Any) -> Any:
    """64-bit numbers inside a ``with`` block; the name of this setting changed between JAX versions."""
    if hasattr(jax, "enable_x64"):
        return jax.enable_x64(True)
    from jax.experimental import enable_x64
    return enable_x64(True)


def _value(e: Any, w: Any, place: dict, jnp: Any) -> Any:
    if not isinstance(e, ParameterExpression):
        return float(e)
    if isinstance(e, Parameter):
        return w[place[e]]
    if e.op == "const":
        return e.value  # type: ignore[attr-defined]
    if hasattr(e, "b"):
        x, y = _value(e.a, w, place, jnp), _value(e.b, w, place, jnp)  # type: ignore[attr-defined]
        return x + y if e.op == "+" else x - y if e.op == "-" else x * y if e.op == "*" else x / y if e.op == "/" else x ** y
    return getattr(jnp, e.op)(_value(e.a, w, place, jnp))  # type: ignore[attr-defined]


def jax_energy(circuit: Any, observable: Any, *, max_qubits: int = 20, max_branches: int = 64) -> Callable[[Any], Any]:
    """Expectation value as a pure JAX function of the angles, in the order of the parameters' names.

    ``jit``, ``grad``, ``vmap`` and ``hessian`` work on it. Each measurement splits the calculation in two, inside the compiled
    function; precision follows the input.
    """
    from .interop import as_ir
    from .qnode_a31 import _paulis, _sign
    from .quantum.simulator import instruction_matrix
    from .sweep_a31 import _waves
    jax, jnp = _jax()
    c = as_ir(circuit)
    n = c.n_qubits
    if n > max_qubits:
        raise ResourceLimitExceeded(f"{n} qubits, {max_qubits} are allowed")
    o = _paulis(observable, n)
    steps = [(i, q, b) for i in c if i.name != "barrier" for q, b in (zip(i.qubits, i.clbits or [None] * len(i.qubits)) if i.name in {"measure", "reset"} else [(None, None)])]
    if any(not i.is_gate and i.name not in {"measure", "reset"} for i, _, _ in steps):
        raise ValidationError("only gates, measurements and resets can be compiled")
    splits = sum(not i.is_gate for i, _, _ in steps)
    if 1 << splits > max_branches:
        raise ResourceLimitExceeded(f"{splits} measurements and resets give 2^{splits} branches, {max_branches} are allowed")
    symbols = sorted(c.parameters, key=lambda p: p.name)
    place = {p: k for k, p in enumerate(symbols)}
    words = [(sum(1 << n - 1 - k for k, p in enumerate(w) if p in "XY"), f * 1j ** w.count("Y") * _sign(n, sum(1 << n - 1 - k for k, p in enumerate(w) if p in "YZ"))) for w, f in o.terms.items()]
    index = np.arange(1 << n)

    def energy(w: Any) -> Any:
        w = jnp.asarray(w)
        if w.shape != (len(symbols),):
            raise ValidationError(f"one number for each of {[p.name for p in symbols]} is needed")
        real = jnp.result_type(w, jnp.float32)
        kind = jnp.result_type(real, jnp.complex64)

        def apply(psi: Any, i: Any) -> Any:
            if any(isinstance(p, ParameterExpression) and p.parameters for p in i.params):
                k, parts = _waves(i.name, len(i.params), len(i.qubits))
                angles = jnp.stack([jnp.asarray(_value(p, w, place, jnp), real) for p in i.params])
                m = jnp.tensordot(jnp.exp(0.5j * (jnp.asarray(k, real) @ angles).astype(kind)), jnp.asarray(parts, kind), 1)
            else:
                m = jnp.asarray(np.asarray(instruction_matrix(i)), kind)
            axes, size = [n - 1 - q for q in i.qubits], len(i.qubits)
            t = jnp.tensordot(m.reshape((2,) * 2 * size), psi.reshape((2,) * n), (list(range(size, 2 * size)), axes))
            return jnp.moveaxis(t, list(range(size)), axes).reshape(-1)

        def follow(at: int, psi: Any, bits: tuple[int, ...]) -> Any:
            while at < len(steps):
                i, q, b = steps[at]
                if i.condition is not None and bits[i.condition[0]] != i.condition[1]:
                    at += 1
                    continue
                if not i.is_gate:
                    total = 0
                    for value in (0, 1):
                        part = jnp.where(jnp.asarray((index >> q & 1) == value), psi, 0)
                        if i.name == "reset" and value:
                            part = part[index ^ (1 << q)]
                        total = total + follow(at + 1, part, bits if b is None else (*bits[:b], value, *bits[b + 1:]))
                    return total
                psi = apply(psi, i)
                at += 1
            return sum(jnp.vdot(psi, (jnp.asarray(f, kind) * psi)[index ^ x]).real for x, f in words)
        start = jnp.zeros(1 << n, kind).at[0].set(1)
        return follow(0, start, (0,) * c.n_clbits)
    return energy


@dataclass(frozen=True)
class TrainingRun:
    energies: np.ndarray
    angles: np.ndarray
    seconds: float


class CompiledTraining:
    """Adam on all angles. ``compiled`` runs all steps inside one compiled function, ``eager`` the same steps one after the other."""

    def __init__(self, circuit: Any, observable: Any, *, steps: int = 100, rate: float = 0.1):
        from .interop import as_ir
        if type(steps) is not int or not 1 <= steps <= 100_000 or not 0 < rate < 100:
            raise ValidationError("steps from 1 to 100000 and a positive rate are needed")
        self.circuit, self.observable, self.steps, self.rate = as_ir(circuit), observable, steps, float(rate)
        self.symbols = sorted(self.circuit.parameters, key=lambda p: p.name)
        if not self.symbols:
            raise ValidationError("the circuit has no parameters")
        self.compile_seconds: float | None = None
        self._loop: Any = None

    def _start(self, start: Sequence[float]) -> np.ndarray:
        x = np.asarray(start, float)
        if x.shape != (len(self.symbols),) or not np.isfinite(x).all():
            raise ValidationError(f"start with one finite number for each of {[p.name for p in self.symbols]}")
        return x

    def eager(self, start: Sequence[float]) -> TrainingRun:
        from .qnode_a31 import circuit_slopes
        x = self._start(start)
        begin, m, v, energies = time.perf_counter(), np.zeros_like(x), np.zeros_like(x), []
        for k in range(1, self.steps + 1):
            e, g = circuit_slopes(self.circuit, self.observable, x)
            energies.append(e)
            m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
            x = x - self.rate * (m / (1 - 0.9 ** k)) / (np.sqrt(v / (1 - 0.999 ** k)) + 1e-8)
        return TrainingRun(np.array(energies), x, time.perf_counter() - begin)

    def compiled(self, start: Sequence[float]) -> TrainingRun:
        """The first call compiles; ``compile_seconds`` holds that time, and it is not part of ``seconds``."""
        jax, jnp = _jax()
        x = self._start(start)
        with _precise(jax):
            if self._loop is None:
                begin = time.perf_counter()
                slope = jax.value_and_grad(jax_energy(self.circuit, self.observable))

                def step(state: Any, k: Any) -> Any:
                    x, m, v = state
                    e, g = slope(x)
                    m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
                    return (x - self.rate * (m / (1 - 0.9 ** k)) / (jnp.sqrt(v / (1 - 0.999 ** k)) + 1e-8), m, v), e
                whole = jax.jit(lambda x: jax.lax.scan(step, (x, jnp.zeros_like(x), jnp.zeros_like(x)), jnp.arange(1, self.steps + 1, dtype=x.dtype)))
                self._loop = whole.lower(jnp.asarray(x)).compile()
                self.compile_seconds = time.perf_counter() - begin
            begin = time.perf_counter()
            (x, _, _), energies = jax.block_until_ready(self._loop(jnp.asarray(x)))
            out = TrainingRun(np.asarray(energies), np.asarray(x), 0.0)
        return TrainingRun(out.energies, out.angles, time.perf_counter() - begin)


def compile_training(circuit: Any, observable: Any, **options: Any) -> CompiledTraining:
    return CompiledTraining(circuit, observable, **options)


def _ansatz(n: int, layers: int) -> CircuitIR:
    c, k = CircuitIR(n), 0
    for _ in range(layers):
        for q in range(n):
            c.append("Ry", [q], [Parameter(f"w{k:03d}")]).append("Rz", [q], [Parameter(f"w{k + 1:03d}")])
            k += 2
        for q in range(n - 1):
            c.cx(q, q + 1)
    for q in range(n):
        c.append("Ry", [q], [Parameter(f"w{k + q:03d}")])
    return c


def training_study(*, steps: int = 200, rate: float = 0.05, seed: int = 0) -> dict[str, Any]:
    """The hydrogen molecule (2 qubits): energies of both ways, cold and warm seconds, and the exact energy."""
    from .quantum.observables import h2_hamiltonian_sto3g
    h = h2_hamiltonian_sto3g()
    t = CompiledTraining(_ansatz(h.n_qubits, 2), h, steps=steps, rate=rate)
    start = np.random.default_rng(seed).normal(scale=0.3, size=len(t.symbols))
    e, cold, warm = t.eager(start), t.compiled(start), min((t.compiled(start) for _ in range(3)), key=lambda r: r.seconds)
    saved = e.seconds - warm.seconds
    return {"qubits": h.n_qubits, "steps": steps, "eager_seconds": e.seconds, "compile_seconds": t.compile_seconds, "cold_seconds": t.compile_seconds + cold.seconds, "warm_seconds": warm.seconds, "runs_until_it_pays": int(np.ceil(t.compile_seconds / saved)) if saved > 0 else None,
            "largest_energy_difference": float(np.abs(e.energies - cold.energies).max()), "largest_angle_difference": float(np.abs(e.angles - cold.angles).max()), "energy": float(cold.energies[-1]), "exact_energy": h.ground_energy()}


def kernel_study(*, qubits: Sequence[int] = (4, 8, 12, 16), layers: int = 3, repeats: int = 5, seed: int = 0) -> list[dict[str, Any]]:
    """One energy: NumPy against JAX with 64 and 32 bits. Compiling, moving the numbers in and out, calculating, memory and error are separate."""
    from .qnode_a31 import _apply, _paulis
    jax, jnp = _jax()
    rng, out = np.random.default_rng(seed), []

    def least(f: Callable[[], Any]) -> tuple[Any, float]:
        best, result = np.inf, None
        for _ in range(repeats):
            start = time.perf_counter()
            result = f()
            best = min(best, time.perf_counter() - start)
        return result, best
    for n in qubits:
        c = _ansatz(n, layers)
        o = _paulis({0: "Z", n - 1: "X"}, n)
        symbols = sorted(c.parameters, key=lambda p: p.name)
        x = rng.uniform(-2, 2, len(symbols))

        def plain() -> float:
            psi = c.bind(dict(zip(symbols, x.tolist()))).statevector()
            return float(np.vdot(psi, _apply(o, psi)).real)
        want, seconds = least(plain)
        for bits in (64, 32):
            with _precise(jax):
                a = x.astype(np.float64 if bits == 64 else np.float32)
                start = time.perf_counter()
                run = jax.jit(jax_energy(c, o)).lower(jnp.asarray(a)).compile()
                compiling = time.perf_counter() - start
                there, into = least(lambda: jax.block_until_ready(jnp.asarray(a)))
                result, calculating = least(lambda: jax.block_until_ready(run(there)))
                got, back = least(lambda: float(np.asarray(result)))
                try:
                    memory = run.memory_analysis()
                    memory = int(memory.temp_size_in_bytes + memory.argument_size_in_bytes + memory.output_size_in_bytes)
                except Exception:  # not every JAX backend reports it
                    memory = None
            each = into + calculating + back
            out.append({"qubits": n, "gates": len(c), "bits": bits, "numpy_seconds": seconds, "compile_seconds": compiling, "transfer_seconds": into + back, "run_seconds": calculating, "calls_until_it_pays": int(np.ceil(compiling / (seconds - each))) if seconds > each else None,
                        "bytes": memory, "error": abs(got - want), "device": str(jax.devices()[0])})
    return out


__all__ = ["jax_energy", "TrainingRun", "CompiledTraining", "compile_training", "training_study", "kernel_study"]
