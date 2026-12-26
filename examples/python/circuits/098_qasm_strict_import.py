"""The importer refuses statements it cannot represent and names the line.
Nothing is dropped silently.
"""
from sansqrit import CircuitIR, ValidationError

source = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\nfrobnicate q[1];\n'
try:
    CircuitIR.from_qasm(source)
except ValidationError as error:
    message = str(error)
else:
    raise AssertionError("unknown gate must be refused")

assert "statement 5" in message and "frobnicate" in message
good = CircuitIR.from_qasm(source.replace("frobnicate q[1];", "x q[1];"))
assert good.count_ops() == {"H": 1, "X": 1}
print(message[:120])
