"""Alpha 31: circuits as pure JAX functions, whole training loops compiled at once, and what that costs."""
import numpy as np
import pytest

from sansqrit.errors import FeatureNotAvailableError, ValidationError
from sansqrit.quantum.circuit_ir import INSTRUCTION_SET, CircuitIR
from sansqrit.quantum.observables import PauliSum
from sansqrit.quantum.parameters import Parameter


def test_without_jax_the_install_command_is_named():
    from sansqrit.jit_a31 import jax_energy
    a = Parameter("a")
    try:
        import jax  # noqa: F401
    except ImportError:
        with pytest.raises(FeatureNotAvailableError, match="pip install"):
            jax_energy(CircuitIR(1).append("Ry", [0], [a]), {0: "Z"})([.1])


def test_compiled_energies_and_slopes_match_the_other_engine():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    from sansqrit.jit_a31 import jax_energy
    from sansqrit.qnode_a31 import circuit_slopes
    names, checked = list(INSTRUCTION_SET), 0
    with jax.enable_x64(True) if hasattr(jax, "enable_x64") else jax.experimental.enable_x64():
        for s in range(10):
            rng = np.random.default_rng(s)
            c, ps = CircuitIR(3, 2), [Parameter(x) for x in "abc"]
            for _ in range(9):
                u, cond = rng.random(), (int(rng.integers(2)), int(rng.integers(2))) if rng.random() < .3 else None
                if u < .15:
                    c.append("measure", [int(rng.integers(3))], clbits=[int(rng.integers(2))], condition=cond)
                elif u < .22:
                    c.append("reset", [int(rng.integers(3))], condition=cond)
                else:
                    g = names[rng.integers(len(names))]
                    a, p = INSTRUCTION_SET[g]
                    c.append(g, rng.permutation(3)[:a or 3].tolist(), [ps[rng.integers(3)] * float(rng.uniform(-2, 2)) + ps[0] * ps[1] for _ in range(p)], condition=cond)
            if not c.parameters:
                continue
            o, x = PauliSum(3, {"ZXI": .5, "IYZ": -1.2, "XXX": .3}), rng.uniform(-2, 2, len(c.parameters))
            value, slope = jax.jit(jax.value_and_grad(jax_energy(c, o, max_branches=4096)))(jnp.asarray(x))
            want, right = circuit_slopes(c, o, x)
            assert abs(value - want) < 1e-12 and np.abs(np.asarray(slope) - right).max() < 1e-11
            checked += 1
    assert checked >= 7


def test_a_training_loop_is_compiled_as_a_whole():
    pytest.importorskip("jax")
    from sansqrit.jit_a31 import compile_training, training_study
    a, b = Parameter("a"), Parameter("b")
    c = CircuitIR(2).append("Ry", [0], [a]).cx(0, 1).append("Rx", [1], [b])
    t = compile_training(c, PauliSum(2, {"ZZ": 1.0, "XI": .5}), steps=60)
    one, two = t.eager([.3, .4]), t.compiled([.3, .4])
    spent, loop = t.compile_seconds, t._loop
    other = t.compiled([.5, -.4])
    close = lambda x, y: np.allclose(np.asarray(x), np.asarray(y), atol=1e-9)
    assert close(one.energies, two.energies) and one.energies[-1] < one.energies[0]
    assert spent > 0 and t.compile_seconds == spent and t._loop is loop and close(other.energies, t.eager([.5, -.4]).energies)  # compiled once
    r = training_study(steps=150)
    assert r["largest_energy_difference"] < 1e-9 and r["largest_angle_difference"] < 1e-6 and r["exact_energy"] - 1e-9 <= r["energy"] < r["exact_energy"] + 1e-2
    with pytest.raises(ValidationError):
        compile_training(CircuitIR(1).h(0), {0: "Z"})


def test_single_energies_are_measured_with_all_their_costs():
    pytest.importorskip("jax")
    from sansqrit.jit_a31 import kernel_study
    rows = kernel_study(qubits=(4, 6), repeats=3)
    assert len(rows) >= 4
    for r in rows:
        assert r["error"] < (1e-12 if r["bits"] == 64 else 1e-4) and r["bytes"] > 0
        assert all(r[k] > 0 for k in ("numpy_seconds", "compile_seconds", "transfer_seconds", "run_seconds"))
    assert {r["bits"] for r in rows} == {32, 64}
