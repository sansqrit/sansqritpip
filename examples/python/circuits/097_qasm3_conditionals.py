"""Round-trip a dynamic circuit through OpenQASM 3.
Measurement, reset and a conditional gate survive the text format.
"""
from sansqrit import CircuitIR
from sansqrit.quantum.simulator import run_counts

c = CircuitIR(2, 2).h(0).measure(0, 0).x(1, condition=(0, 1)).reset(0).measure(1, 1)
text = c.to_qasm3()
back = CircuitIR.from_qasm(text)

assert text.startswith("OPENQASM 3.0;")
assert run_counts(back, shots=300, seed=4) == run_counts(c, shots=300, seed=4)
assert set(run_counts(back, shots=300, seed=4)) == {"00", "11"}
print(text)
