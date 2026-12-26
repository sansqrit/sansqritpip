"""Phase flips shrink coherence but not populations.

For |+> the off-diagonal element becomes (1 - 2p) / 2 while both populations stay one half.
"""
from sansqrit.density import DensityMatrixEngine

for p in (0.0, 0.2, 0.5):
    engine = DensityMatrixEngine(1)
    engine.H(0)
    engine.phase_flip(0, p)
    coherence = engine.rho.get((0, 1), 0)
    assert abs(coherence - (1 - 2 * p) / 2) < 1e-12
    assert abs(engine.probabilities()["0"] - 0.5) < 1e-12
print("p = 0.5 removes all coherence")
