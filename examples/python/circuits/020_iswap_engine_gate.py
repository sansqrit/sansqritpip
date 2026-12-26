"""The iSWAP gate exchanges the excitation and multiplies it by i.
Runs on the sparse QuantumEngine, which only stores non-zero amplitudes.
"""
from sansqrit import QuantumEngine

engine = QuantumEngine.create(2)
engine.X(0)
engine.iSWAP(0, 1)
amps = engine.amplitudes()

assert set(amps) == {2}
assert abs(amps[2] - 1j) < 1e-12
engine.iSWAP(0, 1)
assert abs(engine.amplitudes()[1] + 1) < 1e-12
print("iSWAP applied twice gives -1")
