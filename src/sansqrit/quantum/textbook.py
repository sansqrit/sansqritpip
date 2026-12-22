"""Gate-level textbook algorithms whose answers are decoded only from measurement samples.

Register rows V2-090 (Grover oracle construction), V2-092 (Bernstein-Vazirani),
V2-093 (Simon with GF(2) solve), V2-094 (general and iterative QPE),
V2-095 (amplitude estimation), V2-096 (quantum counting), V2-097 (swap and
Hadamard tests), V2-098 (teleport an arbitrary state), V2-099 (superdense
coding), FP-10. All are exact simulations at small sizes (maturity: educational).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from ..contracts import Maturity
from ..errors import ValidationError
from .circuit_ir import CircuitIR, qft_circuit
from .simulator import StatevectorSimulator, circuit_unitary

EDU = Maturity.EDUCATIONAL.value


@dataclass
class AlgorithmResult:
    answer: object
    counts: dict[str, int]
    circuit: CircuitIR
    success_probability: float | None = None
    details: dict = field(default_factory=dict)
    maturity: str = EDU


def _bits_of(value: int, n: int) -> list[int]:
    return [(value >> i) & 1 for i in range(n)]


# ------------------------------------------------------------------ Grover
def grover_oracle(n: int, marked: Sequence[int]) -> CircuitIR:
    """Phase oracle flipping the sign of each marked basis state, built from X and MCZ gates."""
    c = CircuitIR(n, name="grover_oracle")
    for m in marked:
        if not 0 <= m < (1 << n):
            raise ValidationError(f"marked state {m} out of range for {n} qubits")
        zeros = [q for q in range(n) if not (m >> q) & 1]
        for q in zeros:
            c.x(q)
        if n == 1:
            c.z(0)
        else:
            c.mcz(list(range(n)))
        for q in zeros:
            c.x(q)
    return c


def grover_diffusion(n: int) -> CircuitIR:
    c = CircuitIR(n, name="diffusion")
    for q in range(n):
        c.h(q); c.x(q)
    if n == 1:
        c.z(0)
    else:
        c.mcz(list(range(n)))
    for q in range(n):
        c.x(q); c.h(q)
    return c


def grover_circuit(n: int, marked: Sequence[int], iterations: int | None = None) -> CircuitIR:
    M = len(set(marked))
    if M == 0:
        raise ValidationError("at least one marked state is needed")
    if iterations is None:
        iterations = max(1, int(math.floor(math.pi / 4 * math.sqrt((1 << n) / M))))
    c = CircuitIR(n, name="grover")
    for q in range(n):
        c.h(q)
    orc, dif = grover_oracle(n, marked), grover_diffusion(n)
    for _ in range(iterations):
        c = c.compose(orc).compose(dif)
    c.metadata["iterations"] = iterations
    return c


def grover_search(n: int, marked: Sequence[int] | int, *, shots: int = 1024, seed: int | None = None,
                  iterations: int | None = None) -> AlgorithmResult:
    """Grover search; ``answer`` is the most frequent sampled state."""
    marked = [marked] if isinstance(marked, int) else list(marked)
    c = grover_circuit(n, marked, iterations)
    probs = np.abs(StatevectorSimulator().statevector(c)) ** 2
    p_success = float(sum(probs[m] for m in set(marked)))
    counts = StatevectorSimulator(seed=seed).run(c, shots)
    top = int(max(counts, key=counts.get), 2)
    return AlgorithmResult(top, counts, c, p_success, {"iterations": c.metadata["iterations"], "marked": marked})


# ------------------------------------------------------- Bernstein-Vazirani
def bernstein_vazirani(secret: str | Sequence[int], *, shots: int = 64, seed: int | None = None) -> AlgorithmResult:
    """Recover the secret mask s of f(x) = s.x mod 2 from samples. ``secret`` is msb-first text or a list."""
    bits = [int(ch) for ch in secret] if isinstance(secret, str) else [int(b) for b in secret]
    n = len(bits)
    s_int = int("".join(map(str, bits)), 2)
    c = CircuitIR(n + 1, n, name="bernstein_vazirani")
    c.x(n); c.h(n)
    for q in range(n):
        c.h(q)
    for q in range(n):
        if (s_int >> q) & 1:
            c.cx(q, n)
    for q in range(n):
        c.h(q)
    c.measure(list(range(n)), list(range(n)))
    counts = StatevectorSimulator(seed=seed).run(c, shots)
    decoded = max(counts, key=counts.get)
    return AlgorithmResult(decoded, counts, c, counts[decoded] / shots, {"n": n})


def deutsch_jozsa(n: int, oracle: str | Callable[[CircuitIR], None] = "balanced", *, shots: int = 32,
                  seed: int | None = None) -> AlgorithmResult:
    """Decide constant vs balanced from samples (all-zero input register means constant)."""
    c = CircuitIR(n + 1, n, name="deutsch_jozsa")
    c.x(n); c.h(n)
    for q in range(n):
        c.h(q)
    if oracle == "balanced":
        for q in range(n):
            c.cx(q, n)
    elif oracle == "constant":
        pass
    elif oracle == "constant_one":
        c.x(n)
    elif callable(oracle):
        oracle(c)
    else:
        raise ValidationError("oracle must be 'balanced', 'constant', 'constant_one' or a callable")
    for q in range(n):
        c.h(q)
    c.measure(list(range(n)), list(range(n)))
    counts = StatevectorSimulator(seed=seed).run(c, shots)
    answer = "constant" if counts.get("0" * n, 0) == shots else "balanced"
    return AlgorithmResult(answer, counts, c, None)


# ------------------------------------------------------------------- Simon
def simon_oracle(secret: str) -> CircuitIR:
    """Two-to-one oracle f(x) = f(x xor s) on 2n qubits (inputs 0..n-1, outputs n..2n-1)."""
    n = len(secret)
    s = int(secret, 2)
    c = CircuitIR(2 * n, name="simon_oracle")
    for q in range(n):
        c.cx(q, n + q)
    if s:
        j = max(q for q in range(n) if (s >> q) & 1)
        for q in range(n):
            if (s >> q) & 1:
                c.cx(j, n + q)
    return c


def gf2_nullspace(rows: Sequence[int], n: int) -> list[int]:
    """Basis of {s : y.s = 0 mod 2 for all y in rows} (rows as integers, bit q = column q)."""
    pivot_rows: list[tuple[int, int]] = []  # (pivot column, row) in reduced row echelon form
    for r in rows:
        for col, pr in pivot_rows:
            if (r >> col) & 1:
                r ^= pr
        if r == 0:
            continue
        col = r.bit_length() - 1
        pivot_rows = [(c, pr ^ r if (pr >> col) & 1 else pr) for c, pr in pivot_rows]
        pivot_rows.append((col, r))
    pivots = {c for c, _ in pivot_rows}
    basis = []
    for f in range(n):
        if f in pivots:
            continue
        sol = 1 << f
        for c, pr in pivot_rows:
            if (pr >> f) & 1:
                sol |= 1 << c
        basis.append(sol)
    return basis


def _oracle_output(oracle: CircuitIR, n: int, x: int) -> int:
    psi = np.zeros(1 << (2 * n), dtype=complex)
    psi[x] = 1.0
    out = StatevectorSimulator().statevector(oracle, psi)
    return int(np.argmax(np.abs(out))) >> n


def simon(secret: str, *, seed: int | None = None, max_rounds: int = 64) -> AlgorithmResult:
    """Simon's algorithm: sample y with y.s = 0 and solve the GF(2) system for s."""
    n = len(secret)
    if set(secret) - {"0", "1"} or n == 0:
        raise ValidationError("secret must be a non-empty bit string")
    orc = simon_oracle(secret)
    c = CircuitIR(2 * n, n, name="simon")
    for q in range(n):
        c.h(q)
    c = c.compose(orc)
    for q in range(n):
        c.h(q)
    c.measure(list(range(n)), list(range(n)))
    sim = StatevectorSimulator(seed=seed)
    ys: list[int] = []
    counts: dict[str, int] = {}
    basis = list(range(1, 1))
    for _ in range(max_rounds):
        out = sim.run(c, 1)
        k = next(iter(out))
        counts[k] = counts.get(k, 0) + 1
        if int(k, 2):
            ys.append(int(k, 2))
        basis = gf2_nullspace(ys, n)
        if len(basis) <= 1:
            break
    if len(basis) == 1:
        cand = basis[0]
        # one classical query pair decides between s = cand and s = 0 (one-to-one f)
        answer = format(cand, f"0{n}b") if _oracle_output(orc, n, 0) == _oracle_output(orc, n, cand) else "0" * n
    elif not basis:
        answer = "0" * n
    else:
        answer = None
    return AlgorithmResult(answer, counts, c, None, {"samples": len(ys), "nullspace_dim": len(basis)})


# ---------------------------------------------------------------------- QPE
def state_preparation_unitary(v: Sequence[complex], seed: int = 11) -> np.ndarray:
    """A unitary whose first column is the normalised vector ``v`` (maps |0> to |v>).

    ``v`` must have a power-of-two length, finite entries and a non-zero norm; it is normalised here.
    """
    v = np.asarray(v, dtype=complex).ravel()
    d = len(v)
    if d < 2 or d & (d - 1):
        raise ValidationError(f"state vector length must be a power of two (got {d})", code="SQ-220")
    if not np.all(np.isfinite(v)):
        raise ValidationError("state vector has non-finite entries", code="SQ-220")
    norm = np.linalg.norm(v)
    if norm < 1e-12:
        raise ValidationError("state vector has zero norm", code="SQ-220")
    v = v / norm
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    M[:, 0] = v
    q, r = np.linalg.qr(M)
    q[:, 0] = q[:, 0] * r[0, 0]
    return q


def phase_estimation(unitary: np.ndarray, eigenstate: Sequence[complex] | None = None, n_counting: int = 5, *,
                     shots: int = 1024, seed: int | None = None) -> AlgorithmResult:
    """General QPE for a k-qubit unitary matrix (controlled powers applied as explicit unitaries)."""
    U = np.asarray(unitary, dtype=complex)
    k = int(round(math.log2(U.shape[0])))
    if U.shape != (1 << k, 1 << k):
        raise ValidationError("unitary must be 2^k x 2^k")
    n = n_counting + k
    c = CircuitIR(n, n_counting, name="qpe")
    target = list(range(n_counting, n))
    if eigenstate is not None:
        v = np.asarray(eigenstate, dtype=complex)
        v = v / np.linalg.norm(v)
        q = state_preparation_unitary(v)
        c.unitary(q, list(reversed(target)), label="prep")
    for j in range(n_counting):
        c.h(j)
    for j in range(n_counting):
        Up = np.linalg.matrix_power(U, 1 << j)
        cu = np.eye(2 << k, dtype=complex)
        cu[1 << k:, 1 << k:] = Up
        c.unitary(cu, [j, *reversed(target)], label=f"c-U^{1 << j}")
    c = c.compose(qft_circuit(n_counting, inverse=True), list(range(n_counting)))
    c.measure(list(range(n_counting)), list(range(n_counting)))
    counts = StatevectorSimulator(seed=seed).run(c, shots)
    best = max(counts, key=counts.get)
    phase = int(best, 2) / (1 << n_counting)
    return AlgorithmResult(phase, counts, c, counts[best] / shots, {"resolution": 1 / (1 << n_counting)})


def iterative_phase_estimation(unitary: np.ndarray, eigenstate: Sequence[complex], n_bits: int = 6, *,
                               shots: int = 64, seed: int | None = None) -> AlgorithmResult:
    """Kitaev-style iterative QPE with one ancilla and classical feedback of the phase correction."""
    U = np.asarray(unitary, dtype=complex)
    k = int(round(math.log2(U.shape[0])))
    v = np.asarray(eigenstate, dtype=complex)
    v = v / np.linalg.norm(v)
    bits: list[int] = []
    sim = StatevectorSimulator(seed=seed)
    all_counts: dict[str, int] = {}
    for it in reversed(range(n_bits)):
        n = 1 + k
        c = CircuitIR(n, 1, name=f"iqpe_{it}")
        init = np.kron(v, np.array([1, 0], dtype=complex))  # target (high qubits) x ancilla (qubit 0)
        c.h(0)
        Up = np.linalg.matrix_power(U, 1 << it)
        cu = np.eye(2 << k, dtype=complex)
        cu[1 << k:, 1 << k:] = Up
        c.unitary(cu, [0, *reversed(range(1, n))])
        omega = -2 * math.pi * sum(b / (1 << (m + 2)) for m, b in enumerate(reversed(bits)))
        if omega:
            c.p(omega, 0)
        c.h(0)
        psi = sim.statevector(c, init)
        p1 = float(sum(abs(psi[i]) ** 2 for i in range(len(psi)) if i & 1))
        rng = np.random.default_rng(None if seed is None else seed + it)
        ones = int(rng.binomial(shots, min(1.0, max(0.0, p1))))
        bit = int(ones > shots / 2)
        all_counts[f"bit{it}"] = ones
        bits.append(bit)
    phase = sum(b / (1 << (m + 1)) for m, b in enumerate(reversed(bits[::-1][::-1])))
    phase = sum(bit / (1 << (pos + 1)) for pos, bit in enumerate(reversed(bits)))
    return AlgorithmResult(phase, all_counts, c, None, {"bits": bits[::-1]})


# ------------------------------------------------ amplitude estimation, counting
def amplitude_estimation(state_prep: CircuitIR, good: Callable[[int], bool], n_eval: int = 5, *,
                         shots: int = 1024, seed: int | None = None) -> AlgorithmResult:
    """Canonical QAE: QPE on the Grover operator Q = A S0 A^dag S_good (small circuits; exact operators)."""
    n = state_prep.n_qubits
    A = circuit_unitary(state_prep)
    dim = 1 << n
    S_good = np.diag([-1.0 if good(i) else 1.0 for i in range(dim)]).astype(complex)
    S0 = np.eye(dim, dtype=complex); S0[0, 0] = -1
    Q = -A @ S0 @ A.conj().T @ S_good
    res = phase_estimation(Q, A[:, 0], n_eval, shots=shots, seed=seed)
    theta = math.pi * res.answer  # type: ignore[operator]
    a = math.sin(theta) ** 2
    exact = float(sum(abs(A[i, 0]) ** 2 for i in range(dim) if good(i)))
    res.answer = a
    res.details.update({"exact_probability": exact, "grid_phase": res.answer, "n_eval": n_eval})
    return res


def quantum_counting(n_search: int, marked: Sequence[int], n_eval: int = 6, *, shots: int = 1024,
                     seed: int | None = None) -> AlgorithmResult:
    """Estimate the number of marked items with amplitude estimation over a uniform superposition."""
    prep = CircuitIR(n_search, name="uniform")
    for q in range(n_search):
        prep.h(q)
    marked_set = set(marked)
    res = amplitude_estimation(prep, lambda i: i in marked_set, n_eval, shots=shots, seed=seed)
    res.details["estimated_count_real"] = res.answer * (1 << n_search)  # type: ignore[operator]
    res.answer = int(round(res.answer * (1 << n_search)))  # type: ignore[operator]
    res.details["true_count"] = len(marked_set)
    return res


# ------------------------------------------------------ swap / Hadamard tests
def swap_test(state_a: Sequence[complex], state_b: Sequence[complex], *, shots: int = 4096,
              seed: int | None = None) -> AlgorithmResult:
    """Estimate |<a|b>|^2 = 1 - 2 P(ancilla = 1) from samples."""
    a = np.asarray(state_a, dtype=complex); b = np.asarray(state_b, dtype=complex)
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    k = int(round(math.log2(len(a))))
    if len(a) != len(b) or len(a) != 1 << k:
        raise ValidationError("states must have equal power-of-two length")
    n = 1 + 2 * k
    init = np.kron(np.kron(b, a), np.array([1, 0], dtype=complex))  # qubit 0 ancilla, then a, then b
    c = CircuitIR(n, 1, name="swap_test").h(0)
    for i in range(k):
        c.cswap(0, 1 + i, 1 + k + i)
    c.h(0).measure(0, 0)
    psi = StatevectorSimulator().statevector(c, init)
    p1 = float(sum(abs(psi[i]) ** 2 for i in range(len(psi)) if i & 1))
    rng = np.random.default_rng(seed)
    ones = int(rng.binomial(shots, p1))
    est = max(0.0, 1 - 2 * ones / shots)
    return AlgorithmResult(est, {"0": shots - ones, "1": ones}, c, None,
                           {"exact_overlap": float(abs(np.vdot(a, b)) ** 2)})


def hadamard_test(unitary: np.ndarray, state: Sequence[complex], *, imaginary: bool = False, shots: int = 4096,
                  seed: int | None = None) -> AlgorithmResult:
    """Estimate Re (or Im) <psi|U|psi> from ancilla samples."""
    U = np.asarray(unitary, dtype=complex)
    v = np.asarray(state, dtype=complex); v = v / np.linalg.norm(v)
    k = int(round(math.log2(len(v))))
    c = CircuitIR(1 + k, 1, name="hadamard_test").h(0)
    if imaginary:
        c.sdg(0)
    cu = np.eye(2 << k, dtype=complex); cu[1 << k:, 1 << k:] = U
    c.unitary(cu, [0, *reversed(range(1, k + 1))])
    c.h(0).measure(0, 0)
    psi = StatevectorSimulator().statevector(c, np.kron(v, np.array([1, 0], dtype=complex)))
    p0 = float(sum(abs(psi[i]) ** 2 for i in range(len(psi)) if not i & 1))
    rng = np.random.default_rng(seed)
    zeros = int(rng.binomial(shots, p0))
    est = 2 * zeros / shots - 1
    exact = np.vdot(v, U @ v)
    return AlgorithmResult(est, {"0": zeros, "1": shots - zeros}, c, None,
                           {"exact": float(exact.imag if imaginary else exact.real)})


# --------------------------------------------------- teleportation and coding
def teleport_state(state: Sequence[complex], *, shots: int = 256, seed: int | None = None) -> AlgorithmResult:
    """Teleport an arbitrary one-qubit state using mid-circuit measurement and classical feed-forward.

    The answer is the fidelity of Bob's qubit with the input, verified by an inverse
    preparation on Bob's qubit (all shots should read 0 on clbit 2).
    """
    v = np.asarray(state, dtype=complex); v = v / np.linalg.norm(v)
    prep = np.column_stack([v, [-np.conj(v[1]), np.conj(v[0])]])
    c = CircuitIR(3, 3, name="teleport")
    c.unitary(prep, [0], label="prep")
    c.h(1).cx(1, 2).cx(0, 1).h(0)
    c.measure(0, 0).measure(1, 1)
    c.x(2, condition=(1, 1)).z(2, condition=(0, 1))
    c.unitary(prep.conj().T, [2], label="unprep")
    c.measure(2, 2)
    counts = StatevectorSimulator(seed=seed).run(c, shots)
    ok = sum(v_ for k, v_ in counts.items() if k[0] == "0")
    return AlgorithmResult(ok / shots, counts, c, ok / shots, {"note": "fidelity estimated from verification measurement"})


def superdense_coding(b1: int, b0: int, *, shots: int = 64, seed: int | None = None) -> AlgorithmResult:
    """Send two classical bits with one qubit of a Bell pair; answer decoded from samples as (b1, b0)."""
    c = CircuitIR(2, 2, name="superdense").h(0).cx(0, 1)
    if b0:
        c.x(0)
    if b1:
        c.z(0)
    c.cx(0, 1).h(0).measure([0, 1], [0, 1])
    counts = StatevectorSimulator(seed=seed).run(c, shots)
    k = max(counts, key=counts.get)
    # clbit0 <- qubit0 carries b1 (phase), clbit1 <- qubit1 carries b0 (flip)
    return AlgorithmResult((int(k[-1]), int(k[0])), counts, c, counts[k] / shots)


def bb84(key_length: int = 32, *, eavesdropper: bool = False, seed: int | None = None) -> AlgorithmResult:
    """BB84 teaching channel simulated qubit by qubit (V2-100). Answer is the measured QBER."""
    rng = np.random.default_rng(seed)
    sim = StatevectorSimulator(seed=seed)
    a_bits = rng.integers(0, 2, key_length); a_bases = rng.integers(0, 2, key_length); b_bases = rng.integers(0, 2, key_length)
    e_bases = rng.integers(0, 2, key_length)
    b_bits = []
    for i in range(key_length):
        bit, basis = int(a_bits[i]), int(a_bases[i])
        if eavesdropper:
            c = CircuitIR(1, 1)
            if bit: c.x(0)
            if basis: c.h(0)
            if e_bases[i]: c.h(0)
            c.measure(0, 0)
            bit = int(next(iter(sim.run(c, 1))))
            basis = int(e_bases[i])
        c = CircuitIR(1, 1)
        if bit: c.x(0)
        if basis: c.h(0)
        if b_bases[i]: c.h(0)
        c.measure(0, 0)
        b_bits.append(int(next(iter(sim.run(c, 1)))))
    keep = [i for i in range(key_length) if a_bases[i] == b_bases[i]]
    errors = sum(int(a_bits[i]) != b_bits[i] for i in keep)
    qber = errors / max(1, len(keep))
    return AlgorithmResult(qber, {}, CircuitIR(1), None, {"sifted_length": len(keep), "errors": errors,
                                                           "alice_key": [int(a_bits[i]) for i in keep],
                                                           "bob_key": [b_bits[i] for i in keep]})
