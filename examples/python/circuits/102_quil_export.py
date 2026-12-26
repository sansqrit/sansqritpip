"""Export a circuit in Rigetti Quil syntax.
Standard gates appear by name with their qubit numbers.
"""
from sansqrit import CircuitIR, to_quil

c = CircuitIR(3, 3).h(0).cx(0, 1).rz(0.5, 2).ccx(0, 1, 2).measure_all()
lines = [line.strip() for line in to_quil(c).splitlines() if line.strip()]

assert "H 0" in lines
assert "CNOT 0 1" in lines
assert "CCNOT 0 1 2" in lines
assert sum(line.startswith("MEASURE") for line in lines) == 3
print("\n".join(lines))
