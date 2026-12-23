"""Kernels against dense states, a published example and the exact matrix; no training step sees a held-out row."""
import numpy as np
import pytest

from sansqrit.autodiff_a28 import Var, check_gradient, overlaps
from sansqrit.errors import ValidationError
from sansqrit.kernels_a28 import FidelityKernel, KernelBlocks, LandmarkKernel, ProjectedKernel, RepairedKernel, TrainedKernel, alignment, feature_map, landmark_study, repair
from sansqrit.study_a28 import classical_families, compare, dataset, kernel_ridge

MAP = feature_map(2, qubits=2, layers=2)
X = np.random.default_rng(0).normal(size=(40, 2))


def test_fidelity_and_projected_kernels_against_circuits():
    w = np.random.default_rng(1).normal(size=MAP.n_weights)
    s = np.array([np.asarray(MAP.circuit(r, w).statevector()) for r in X[:6]])
    assert FidelityKernel(MAP, w)(X[:6], X[:4]) == pytest.approx(np.abs(s.conj() @ s[:4].T) ** 2, abs=1e-12)
    pauli = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    f = np.array([[np.vdot(v, np.kron(np.eye(2), p) @ v).real if q == 0 else np.vdot(v, np.kron(p, np.eye(2)) @ v).real for q in (0, 1) for p in pauli] for v in s])
    k = ProjectedKernel(MAP, w, gamma=0.7)
    assert k.features(X[:6]) == pytest.approx(f, abs=1e-12)
    assert k(X[:6], X[:3]) == pytest.approx(np.exp(-0.7 * ((f[:, None] - f[None, :3]) ** 2).sum(-1)), abs=1e-12)


def test_measured_kernel_is_symmetric_repeatable_and_unbiased():
    exact = FidelityKernel(MAP)(X)
    k = FidelityKernel(MAP, shots=100, seed=1)
    m = k(X)
    assert (m == m.T).all() and (np.diag(m) == 1).all() and (k(X[5:9], X[:3]) == m[5:9, :3]).all()
    mean = np.mean([FidelityKernel(MAP, shots=100, seed=s)(X[:8]) for s in range(60)], axis=0)
    assert np.abs(mean - exact[:8, :8]).max() < 5 * 0.5 / np.sqrt(6000)
    assert (FidelityKernel(MAP, shots=100, seed=2)(X) != m).any()


def test_repairs():
    # N. J. Higham, "Computing the nearest correlation matrix" (2002), section 5
    r = repair([[1, 1, 0], [1, 1, 1], [0, 1, 1]], "nearest")["matrix"]
    assert r == pytest.approx(np.array([[1, 0.7607, 0.1573], [0.7607, 1, 0.7607], [0.1573, 0.7607, 1]]), abs=1e-4)
    m = FidelityKernel(MAP, shots=50, seed=3)(X)
    out = {k: repair(m, k) for k in ("clip", "shift", "nearest")}
    assert out["clip"]["negative"] > 0 and all(v["smallest_after"] > -1e-10 for v in out.values())
    assert out["clip"]["moved"] <= out["nearest"]["moved"] + 1e-9 <= out["shift"]["moved"] + 2e-9  # clip is the nearest without a condition
    assert np.diag(out["nearest"]["matrix"]) == pytest.approx(np.ones(40))
    e = np.linalg.eigvalsh(m)
    assert out["clip"]["moved"] == pytest.approx(np.sqrt((e[e < 0] ** 2).sum()), abs=1e-9)
    good = FidelityKernel(MAP)(X)
    assert repair(good)["matrix"] == pytest.approx(good, abs=1e-12)
    k = RepairedKernel(FidelityKernel(MAP, shots=50, seed=3)).fit(X, None)
    assert np.linalg.eigvalsh(k(X, X))[0] > -1e-10 and k(X[:5].copy(), X) == pytest.approx(k(X, X)[:5], abs=1e-9)  # training rows given again agree with the repaired matrix
    with pytest.raises(ValidationError):
        k(X, X[:3])
    for bad in (np.ones((2, 3)), [[1, 2], [0, 1]], [[np.nan]]):
        with pytest.raises(ValidationError):
            repair(bad)
    with pytest.raises(ValidationError):
        repair([[2.0]], "nearest")


def test_alignment_and_its_derivative():
    y = np.sign(X[:12, 0] * X[:12, 1])
    assert float(alignment(Var(np.outer(y, y)), y).value) == pytest.approx(1)
    from sansqrit.ml_tools import kernel_alignment
    k = FidelityKernel(MAP)(X[:12])
    assert float(alignment(Var(k), y).value) == pytest.approx(kernel_alignment(k, y))
    w = np.random.default_rng(4).normal(size=MAP.n_weights)
    assert check_gradient(lambda v: alignment(overlaps(MAP, X[:12], v), y), w) < 1e-7
    with pytest.raises(ValidationError):
        alignment(Var(k), np.ones(12))


def test_training_raises_alignment_and_uses_training_rows_only():
    x, y = dataset("rings", 80, seed=2)
    k = TrainedKernel(MAP, steps=40).fit(x[:50], y[:50], 0)
    assert k.alignment[-1] > k.alignment[0] + 0.05
    seen = []

    class Watch(TrainedKernel):
        def fit(self, a, b, seed=0):
            seen.append(np.array(a))
            return super().fit(a, b, seed)
    r = compare({"trained": [("a", kernel_ridge(Watch(MAP, steps=5)))], "untrained": [("a", kernel_ridge(FidelityKernel(MAP)))]}, x, y, seeds=(0,), scale=False)
    assert len(seen) == 1 and len(seen[0]) == r["runs"][0]["rows"]["train"]
    from sansqrit.study_a28 import split
    held = x[np.concatenate([split(80, 0, y=y)[p] for p in ("validation", "test")])]
    assert not (seen[0][:, None] == held[None]).all(-1).any()


def test_landmarks():
    full = FidelityKernel(MAP)
    k = LandmarkKernel(full, 40, method="random").fit(X)
    assert k(X, X) == pytest.approx(full(X), abs=1e-6)  # all rows as landmarks: nothing is lost
    rows = landmark_study(full, X, [2, 5, 10])
    assert all(r["error"] >= r["best_possible"] - 1e-9 for r in rows)
    for method in ("pivoted", "random"):
        e = [r["error"] for r in rows if r["method"] == method]
        assert e[0] > e[1] > e[2]
    # two qubits: the kernel matrix has rank at most 16, so 16 good landmarks are enough
    assert np.abs(LandmarkKernel(full, 16).fit(X)(X, X) - full(X)).max() < 1e-4
    small = LandmarkKernel(full, 5).fit(X)
    assert small.pairs == 200 and small.features(X[:3]).shape == (3, 5) and len(set(small.picked)) == 5
    assert np.linalg.eigvalsh(full(X) - small(X, X))[0] > -1e-8  # never above the true kernel


@pytest.mark.parametrize("shots", [None, 60])
def test_blocks_are_reused_and_equal(shots):
    k = FidelityKernel(MAP, shots=shots)
    blocks = KernelBlocks(k, block=8)
    first = blocks(X[:32])
    assert first == pytest.approx(k(X[:32]), abs=1e-14) and blocks.stats["pairs_calculated"] == 10 * 64  # the other half is the mirror image
    grown = blocks(X)
    assert blocks.stats["pairs_calculated"] == 15 * 64 and grown == pytest.approx(k(X), abs=1e-14) and (grown[:32, :32] == first).all()
    before = blocks.stats["pairs_calculated"]
    assert (blocks(X) == grown).all() and blocks.stats["pairs_calculated"] == before
    y = X.copy(); y[0, 0] = np.nextafter(y[0, 0], 9)  # the smallest possible change makes new blocks
    blocks(y)
    assert blocks.stats["pairs_calculated"] == before + 5 * 64
    tiny = KernelBlocks(k, block=8, max_bytes=8 * 64 * 3)
    assert tiny(X) == pytest.approx(k(X), abs=1e-14) and tiny.bytes <= 8 * 64 * 3 and tiny.stats["evicted"] > 0
    other = KernelBlocks(FidelityKernel(MAP, 2 * np.ones(MAP.n_weights), shots=shots), block=8)
    other._kept = blocks._kept
    with pytest.raises(ValidationError):
        KernelBlocks(ProjectedKernel(MAP))


def test_kernels_next_to_tuned_classical_methods():
    x, y = dataset("moons", 80, seed=1, noise=0.15)
    quantum = [(f"trained, ridge {r}", kernel_ridge(TrainedKernel(MAP, steps=20), r)) for r in (1e-2, 1e-1)]
    r = compare({"quantum kernel": quantum, **classical_families(2, trials=2, steps=60)}, x, y, seeds=(0, 1))
    assert r["table"]["quantum kernel"]["auc"] > 0.85 and r["table"]["RBF kernel"]["auc"] > 0.85
    assert "advantage" in r["scope"] and r["trials_per_family"] == {k: 2 for k in r["table"]}
