"""Compile with a step-by-step certificate and check it independently.
The same certificate is rejected for a different source circuit.
"""
from sansqrit import CircuitIR, check_certificate, compile_with_proof
from sansqrit.errors import VerificationError

c = CircuitIR(2).h(0).h(0).s(1).s(1).cx(0, 1)
certificate = compile_with_proof(c)
assert check_certificate(certificate, source=c)["valid"]

other = CircuitIR(2).x(0).cx(0, 1)
try:
    check_certificate(certificate, source=other)
except VerificationError as error:
    rejected = str(error)
else:
    raise AssertionError("certificate accepted for the wrong source")
assert "another source" in rejected
print("certificate ok; wrong source:", rejected)
