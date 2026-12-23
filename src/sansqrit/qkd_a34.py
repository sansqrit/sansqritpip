"""Key distribution, shared secrets and message tags: simulations that show what a protocol notices and what it costs.

Every number is for the model described in the function. Real devices leak in ways that no model here contains. Do not protect real data with
keys made here: the randomness is a seeded simulation and the code is not hardened against timing attacks.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import beta

from .errors import ValidationError
from .links_a34 import Link, _pair, dense_coding, density, werner


def binary_entropy(p: float) -> float:
    if not 0 <= p <= 1:
        raise ValidationError("a chance is between 0 and 1")
    return 0.0 if p in (0, 1) else float(-p * math.log2(p) - (1 - p) * math.log2(1 - p))


def _between(k: int, n: int, risk: float) -> tuple[float, float]:
    """Clopper-Pearson limits: each side is wrong with at most this chance."""
    if n == 0:
        return 0.0, 1.0
    return (float(beta.ppf(risk, k, n - k + 1)) if k else 0.0), (float(beta.ppf(1 - risk, k + 1, n - k)) if k < n else 1.0)


# ------------------------------------------------------------------ entangled pairs
def _spin(angle: float) -> np.ndarray:
    return np.array([[math.cos(angle), math.sin(angle)], [math.sin(angle), -math.cos(angle)]])


def correlation(pair: Any, a: float, b: float) -> float:
    """Mean product of two results, measured in the directions ``cos a Z + sin a X`` and ``cos b Z + sin b X``."""
    return float(np.trace(density(pair) @ np.kron(_spin(a), _spin(b))).real)


_CHSH = ((0.0, math.pi / 4, 1), (0.0, 3 * math.pi / 4, -1), (math.pi / 2, math.pi / 4, 1), (math.pi / 2, 3 * math.pi / 4, 1))


def chsh_value(pair: Any) -> float:
    """At most 2 without entanglement, at most 2.83 with it."""
    return sum(s * correlation(pair, a, b) for a, b, s in _CHSH)


def key_per_pair(error: float, chsh: float) -> float:
    """Secret bits per key pair that no attack on single pairs can reach, judged only by errors and the CHSH value, whatever the devices do inside. Never below 0."""
    if chsh <= 2:
        return 0.0
    guess = (1 + math.sqrt(min((chsh / 2) ** 2 - 1, 1.0))) / 2
    return max(0.0, 1 - binary_entropy(error) - binary_entropy(guess))


def intercepted(pair: Any, share: float, *, basis: str = "Z") -> np.ndarray:
    """The pairs when somebody measures this share of them in one basis and sends the result on."""
    if not 0 <= share <= 1 or basis not in ("Z", "X", "Y"):
        raise ValidationError("a share between 0 and 1 and a basis Z, X or Y are needed")
    broken = np.zeros(4)
    broken[[0, {"X": 1, "Z": 2, "Y": 3}[basis]]] = 0.5
    p = _pair(pair)
    after = np.array([sum(p[a] * broken[a ^ e] for a in range(4)) for e in range(4)])
    return (1 - share) * p + share * after


def e91(pair: Any, rounds: int, *, link: Link | None = None, risk: float = 1e-6, seed: int = 0) -> dict[str, Any]:
    """Ekert's protocol: three directions each, equal ones give key bits, the others test the CHSH inequality.

    The secret length uses the lower limit of the CHSH value and the upper limit of the error, each wrong with at most ``risk`` per limit.
    It assumes the same pair in every round and attacks on single pairs."""
    if not 100 <= rounds <= 100_000_000:
        raise ValidationError("100 to 100 million rounds")
    rng = np.random.default_rng(seed)
    alice, bob = (0.0, math.pi / 4, math.pi / 2), (math.pi / 4, math.pi / 2, 3 * math.pi / 4)
    settings = rng.multinomial(rounds, [1 / 9] * 9)
    same = {}
    for k, n in enumerate(settings):
        a, b = alice[k // 3], bob[k % 3]
        same[a, b] = int(rng.binomial(n, (1 + correlation(pair, a, b)) / 2)), int(n)
    sifted = [same[a, a] for a in alice[1:]]
    n = sum(x[1] for x in sifted)
    errors = n - sum(x[0] for x in sifted)
    s = sum(g * (2 * same[a, b][0] / max(same[a, b][1], 1) - 1) for a, b, g in _CHSH)
    low = sum(2 * (_between(*same[a, b], risk)[0] if g > 0 else 1 - _between(*same[a, b], risk)[1]) - 1 for a, b, g in _CHSH)
    e_high = _between(errors, n, risk)[1]
    secret = int(n * key_per_pair(min(e_high, 0.5), low))
    return {"rounds": rounds, "sifted": n, "error": errors / max(n, 1), "chsh": s, "chsh_at_least": low, "secret_bits": secret, "accepted": secret > 0, "announced_bits": 4 * rounds,
            "time": None if link is None else rounds * link.attempt_time / link.chance + link.length}


# ------------------------------------------------------------------ weak laser pulses
@dataclass(frozen=True)
class PulseChannel:
    """Chance of a click and of a wrong bit when a pulse holds n photons."""

    click: Callable[[int], float]
    wrong: Callable[[int], float]


def fibre(transmission: float, *, dark: float = 1e-6, misaligned: float = 0.01) -> PulseChannel:
    """Every photon arrives with ``transmission``; ``dark`` clicks come without light and are wrong in half of the cases."""
    if not 0 <= transmission <= 1 or not 0 <= dark < 1 or not 0 <= misaligned <= 0.5:
        raise ValidationError("these are chances")

    def click(n):
        return 1 - (1 - dark) * (1 - transmission) ** n

    def wrong(n):
        seen = 1 - (1 - transmission) ** n
        total = click(n)
        return 0.5 if total == 0 else (misaligned * seen + 0.5 * (total - seen)) / total
    return PulseChannel(click, wrong)


def photon_splitting(honest: PulseChannel, intensity: float) -> PulseChannel:
    """An attacker keeps one photon of every pulse with several, sends the rest without loss and blocks single photons until the clicks of the signal look the same."""
    p = [math.exp(-intensity) * intensity**n / math.factorial(n) for n in range(40)]
    want = sum(q * honest.click(n) for n, q in enumerate(p))
    many = sum(p[2:])
    rest = want - p[0] * honest.click(0)
    single, multi = (0.0, rest / many) if rest <= many else ((rest - many) / p[1], 1.0)
    return PulseChannel(lambda n: honest.click(0) if n == 0 else single if n == 1 else multi, lambda n: 0.5 if n == 0 else 0.01)


def _gain(channel: PulseChannel, x: float) -> tuple[float, float]:
    p = [math.exp(-x) * x**n / math.factorial(n) for n in range(60)]
    q = sum(a * channel.click(n) for n, a in enumerate(p))
    return q, sum(a * channel.click(n) * channel.wrong(n) for n, a in enumerate(p)) / q if q else 0.5


def decoy_bb84(channel: PulseChannel, *, signal: float = 0.5, decoy: float = 0.1, pulses: int = 10_000_000, correction: float = 1.16, risk: float = 1e-7, seed: int | None = 0) -> dict[str, Any]:
    """BB84 with laser pulses of three strengths (signal, decoy, dark). Clicks of the weak pulses reveal how many single photons arrive.

    ``pulses`` per strength; ``seed=None`` uses exact averages without statistics. ``without_decoy`` is what the signal alone allows when every pulse
    with several photons is given to the attacker. Rates are secret bits per signal pulse, for long keys and attacks on single pulses."""
    if not 0 < decoy < signal <= 2 or pulses < 1000 or correction < 1:
        raise ValidationError("0 < decoy < signal <= 2, at least 1000 pulses and a correction factor of at least 1 are needed")
    rng, seen = None if seed is None else np.random.default_rng(seed), []
    for x in (signal, decoy, 0.0):
        q, e = _gain(channel, x)
        if rng is None:
            seen.append(((q, q, q), (q * e,) * 3))
        else:
            k = int(rng.binomial(pulses, q))
            w = int(rng.binomial(k, e))
            seen.append(((k / pulses, *_between(k, pulses, risk)), (w / pulses, *_between(w, pulses, risk))))
    (qs, qs_low, qs_high), (ws, _, ws_high) = seen[0]
    (_, qd_low, _), (_, _, wd_high) = seen[1]
    (_, y0_low, y0_high), _ = seen[2]
    m, v = signal, decoy
    single = max(0.0, m / (m * v - v * v) * (qd_low * math.exp(v) - qs_high * math.exp(m) * v * v / (m * m) - (m * m - v * v) / (m * m) * y0_high))
    wrong = min(0.5, max(0.0, (wd_high * math.exp(v) - 0.5 * y0_low) / (single * v))) if single > 0 else 0.5
    e = min(0.5, ws_high / qs_high) if qs_high else 0.5
    cost = qs_high * correction * binary_entropy(e)

    def rate(q1, e1):
        return max(0.0, 0.5 * (q1 * (1 - binary_entropy(min(e1, 0.5))) - cost))
    alone = max(0.0, qs_low - (1 - math.exp(-m) * (1 + m)))
    return {"clicks": qs, "error": ws / qs if qs else 0.5, "single_clicks_at_least": single, "single_error_at_most": wrong, "secret_rate": rate(single * m * math.exp(-m), wrong),
            "without_decoy": rate(alone, ws_high / alone) if alone > 0 else 0.0, "true_single_clicks": channel.click(1), "true_single_error": channel.wrong(1)}


# ------------------------------------------------------------------ a relay that nobody trusts
def relay_qkd(rounds: int, *, transmission: float = 0.5, noise: Any = (1.0, 0.0, 0.0, 0.0), relay: str = "honest", correction: float = 1.16, seed: int = 0) -> dict[str, Any]:
    """Both sides send single photons to a relay that announces which of two Bell states it saw (light optics sees two of the four).

    ``noise``: Pauli errors on each way. ``relay``: "honest", "random" (announces without measuring) or "measures" (reads both bits and announces what fits).
    Key bits come from basis Z, the test from basis X; a relay that learns the key makes errors in X. Detectors without dark clicks."""
    if relay not in ("honest", "random", "measures") or not 100 <= rounds <= 50_000_000 or not 0 <= transmission <= 1:
        raise ValidationError("relay is 'honest', 'random' or 'measures'; 100 to 50 million rounds")
    p, rng = _pair(noise), np.random.default_rng(seed)
    basis_a, basis_b, a, b = (rng.integers(2, size=rounds) for _ in range(4))
    keep = basis_a == basis_b
    arrived = rng.random(rounds) < transmission**2
    errors = rng.choice(4, size=(2, rounds), p=p)
    x, z = (errors[0] ^ errors[1]) & 1, (errors[0] ^ errors[1]) >> 1
    # the Bell state seen: parity in Z (1 = different) and sign (1 = minus); in the basis that was not used the parity is random
    differ = np.where(basis_a == 0, a ^ b ^ x, rng.integers(2, size=rounds))
    minus = np.where(basis_a == 1, a ^ b ^ z, rng.integers(2, size=rounds))
    if relay == "honest":
        announced = arrived & (differ == 1)
    elif relay == "random":
        announced, minus = arrived & (rng.random(rounds) < 0.5), rng.integers(2, size=rounds)
    else:  # both photons are measured in Z
        ra, rb = (np.where(basis_a == 0, v, rng.integers(2, size=rounds)) for v in (a, b))
        announced, minus = arrived & (ra != rb), rng.integers(2, size=rounds)
    out: dict[str, Any] = {"rounds": rounds}
    for name, k in (("Z", 0), ("X", 1)):
        use = keep & announced & (basis_a == k)
        guess = b ^ 1 if k == 0 else b ^ minus
        n = int(use.sum())
        out[name] = {"kept": n, "error": float((guess[use] != a[use]).mean()) if n else 0.5}
    e_z, e_x = min(out["Z"]["error"], 0.5), min(out["X"]["error"], 0.5)
    out["secret_rate"] = max(0.0, out["Z"]["kept"] / rounds * (1 - binary_entropy(e_x) - correction * binary_entropy(e_z)))
    return out


# ------------------------------------------------------------------ a secret for several people
def share_secret(parties: int, rounds: int, *, arms: Sequence[Any] | None = None, seed: int = 0) -> dict[str, Any]:
    """The first party shares random bits with the others by states |0..0> + |1..1>: all others together know the bit, any smaller group knows nothing.

    Everybody measures X or Y at random; rounds with an odd number of Y are dropped. ``arms``: Pauli errors on the way to each party."""
    arms = [werner(1.0)] * parties if arms is None else [_pair(a) for a in arms]
    if not 3 <= parties <= 16 or len(arms) != parties or not 1 <= rounds <= 10_000_000:
        raise ValidationError("3 to 16 parties with one arm each")
    rng = np.random.default_rng(seed)
    y = rng.integers(2, size=(rounds, parties))
    use = y.sum(axis=1) % 2 == 0
    y = y[use]
    bits = rng.integers(2, size=y.shape)
    bits[:, 0] = (bits[:, 1:].sum(axis=1) + y.sum(axis=1) // 2) % 2  # without errors the product of all results is fixed
    for j, p in enumerate(arms):
        e = rng.choice(4, size=len(y), p=p)
        bits[:, j] ^= (e >> 1) ^ (e & 1 & y[:, j])
    together = (bits[:, 1:].sum(axis=1) + y.sum(axis=1) // 2) % 2
    return {"rounds": rounds, "kept": len(y), "error": float((together != bits[:, 0]).mean()), "bits": bits, "directions": y, "recovered": together, "qubits": parties * rounds, "announced_bits": parties * rounds}


# ------------------------------------------------------------------ from raw bits to a key
def correct_errors(alice: Any, bob: Any, error: float, *, passes: int = 4, extra: int = 12, seed: int = 0) -> dict[str, Any]:
    """Cascade: both sides compare parities of blocks and search the differences. Returns Bob's corrected bits and how many parities were told to everyone.

    ``extra`` passes over random halves are rarely needed and tell two parities each; each misses remaining errors in about half of the cases. The result can still differ, so compare tags."""
    a, b = (np.array(x, dtype=np.int64) % 2 for x in (alice, bob))
    if a.shape != b.shape or a.ndim != 1 or not len(a) or not 0 < error < 0.5:
        raise ValidationError("two equally long rows of bits and an expected error between 0 and 1/2 are needed")
    rng, n, told = np.random.default_rng(seed), len(a), 0
    size, blocks, home = max(2, math.ceil(0.73 / error)), [], []

    def search(where):
        nonlocal told
        while len(where) > 1:
            half = where[: len(where) // 2]
            told += 1
            where = half if (a[half].sum() ^ b[half].sum()) & 1 else where[len(where) // 2:]
        return int(where[0])
    for turn in range(passes + extra):
        if turn >= passes:
            size = (n + 1) // 2
        order = rng.permutation(n) if blocks else np.arange(n)
        new = [order[i:i + size] for i in range(0, n, size)]
        told += len(new)
        where = np.empty(n, int)
        for k, block in enumerate(new):
            where[block] = k
        blocks.append(new)
        home.append(where)
        odd = {(len(blocks) - 1, k) for k, block in enumerate(new) if (a[block].sum() ^ b[block].sum()) & 1}
        while odd:
            j, k = min(odd, key=lambda t: len(blocks[t[0]][t[1]]))
            hit = search(blocks[j][k])
            b[hit] ^= 1
            for i in range(len(blocks)):
                odd ^= {(i, int(home[i][hit]))}
        size = min(2 * size, n)
    return {"bits": b.astype(np.uint8), "told": told, "efficiency": told / (n * binary_entropy(error)), "corrected": int((b != np.array(bob) % 2).sum())}


def compress(bits: Any, length: int, *, seed: int) -> np.ndarray:
    """Multiply with a random Toeplitz matrix. The seed may be public; what somebody knew about parts of the long key says almost nothing about the short one."""
    x = np.asarray(bits, float) % 2
    if x.ndim != 1 or not 0 <= length <= len(x):
        raise ValidationError("the new length is between 0 and the old one")
    if length == 0:
        return np.zeros(0, np.uint8)
    d = np.random.default_rng(seed).integers(2, size=len(x) + length - 1).astype(float)
    return (np.rint(fftconvolve(d, x)[len(x) - 1:len(x) + length - 1]).astype(np.int64) % 2).astype(np.uint8)


_PRIME = (1 << 127) - 1


def tag(message: bytes, key: tuple[int, int]) -> int:
    """A tag that can be used once per key: a polynomial in the first number, hidden by the second. Forging succeeds with a chance below (blocks + 1) / 2^126."""
    r, s = key
    if not 0 <= r < _PRIME or not 0 <= s < _PRIME:
        raise ValidationError("the key is two numbers below 2^127 - 1")
    total = 0
    for i in range(0, len(message), 15):
        total = (total + int.from_bytes(message[i:i + 15] + b"\x01", "little")) * r % _PRIME
    return (total + s) % _PRIME


def secret_length(key_bits: int, tested: int, error: float, told: int, *, risk: float = 1e-9, check_risk: float = 1e-12) -> int:
    """How many bits are secret after BB84 with single photons, for finite numbers and any attack (Tomamichel, Lim, Gisin, Renner 2012). ``error`` is the largest error rate accepted in the test."""
    if key_bits < 1 or tested < 1:
        return 0
    n, k = key_bits, tested
    extra = math.sqrt((n + k) / (n * k) * (k + 1) / k * math.log(2 / risk))
    if error + extra >= 0.5:
        return 0
    return max(0, math.floor(n * (1 - binary_entropy(error + extra)) - told - math.log2(2 / (risk**2 * check_risk))))


def bb84_session(raw_pairs: int, pair: Any, *, limit: float = 0.05, risk: float = 1e-9, link: Link | None = None, seed: int = 0) -> dict[str, Any]:
    """All steps of BB84 with noisy pairs or an attacker: compare directions, test basis X, correct basis Z, check, compress. Ends without a key when the test fails."""
    if not 1000 <= raw_pairs <= 20_000_000 or not 0 < limit < 0.5:
        raise ValidationError("1000 to 20 million pairs and a limit between 0 and 1/2 are needed")
    rng = np.random.default_rng(seed)
    basis = rng.integers(2, size=(2, raw_pairs))
    e = rng.choice(4, size=raw_pairs, p=_pair(pair))
    a = rng.integers(2, size=raw_pairs)
    use_z, use_x = (basis[0] == 0) & (basis[1] == 0), (basis[0] == 1) & (basis[1] == 1)
    key_a, key_b = a[use_z], (a ^ (e & 1))[use_z]
    tested = int(use_x.sum())
    seen = float((e[use_x] >> 1).mean()) if tested else 0.5
    out: dict[str, Any] = {"pairs": raw_pairs, "sifted": len(key_a), "tested": tested, "test_error": seen, "key": None, "secret_bits": 0, "told": 0, "time": None if link is None else raw_pairs * link.attempt_time / link.chance}
    if seen > limit:
        return {**out, "state": "stopped: too many errors in the test"}
    fixed = correct_errors(key_a, key_b, max(limit, 0.005), seed=seed + 1)
    r = int(rng.integers(1 << 62)) << 62 | int(rng.integers(1 << 62))
    check = [tag(np.packbits(v).tobytes(), (r, 0)) >> 80 for v in (key_a.astype(np.uint8), fixed["bits"])]  # 47 bits are told
    out["told"] = fixed["told"] + 47
    if check[0] != check[1]:
        return {**out, "state": "stopped: the corrected keys differ"}
    length = secret_length(len(key_a), tested, limit, out["told"], risk=risk)
    if length == 0:
        return {**out, "state": "stopped: too few bits for a secret key"}
    s = int(rng.integers(1 << 62))
    keys = compress(key_a, length, seed=s), compress(fixed["bits"], length, seed=s)
    wrong = fixed["corrected"] / len(key_a)  # the efficiency refers to the errors that were there, not to the allowed ones
    return {**out, "state": "key", "key": keys[0], "key_of_bob": keys[1], "secret_bits": length, "correction_efficiency": out["told"] / (len(key_a) * binary_entropy(wrong)) if wrong else None}


def noise_study(fidelities: Sequence[float] = (1.0, 0.95, 0.9, 0.85, 0.78, 0.7, 0.5, 0.25)) -> list[dict[str, float]]:
    """What pairs with equally likely errors are good for. Exact values; "known" are the textbook formulas in the fidelity."""
    out = []
    for f in fidelities:
        p, v = werner(f), (4 * f - 1) / 3
        rho = density(p)
        flipped = rho.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)
        e = float(p[1] + p[3])
        out.append({"fidelity": f, "chsh": chsh_value(p), "chsh_known": 2 * math.sqrt(2) * v, "entangled": bool(np.linalg.eigvalsh(flipped)[0] < -1e-12), "error": e, "error_known": (1 - v) / 2,
                    "teleport_fidelity": (2 * f + 1) / 3, "key_bb84": max(0.0, 1 - 2 * binary_entropy(e)) if e < 0.5 else 0.0, "key_any_device": key_per_pair(e, chsh_value(p)) if e < 0.5 else 0.0, "bits_per_qubit": dense_coding(p)["bits_per_use"]})
    return out


__all__ = ["binary_entropy", "correlation", "chsh_value", "key_per_pair", "intercepted", "e91", "PulseChannel", "fibre", "photon_splitting", "decoy_bb84", "relay_qkd", "share_secret", "correct_errors", "compress", "tag", "secret_length", "bb84_session", "noise_study"]
