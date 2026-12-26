"""Export a circuit to QIR, the LLVM form of quantum programs, and read it back.
The text passes the base profile check.
"""
from sansqrit import CircuitIR, from_qir, to_qir
from sansqrit.qir_a29 import check_qir

c = CircuitIR(2, 2).h(0).cx(0, 1).measure_all()
text = to_qir(c)
check_qir(text, "base")
program = from_qir(text)
probabilities = program.probabilities()

assert "__quantum__qis__h__body" in text
assert set(probabilities) == {"00", "11"}
assert abs(probabilities["00"] - 0.5) < 1e-12
print(len(text.splitlines()), "lines of QIR")
