"""Two exact methods agree on every entry.

Structure used: Clifford+T circuit, folded store against a plain exact array.
"""
from sansqrit.exact_a31 import exact_unitary
from sansqrit.matrix_engine import MatrixEngine
from sansqrit.quantum.circuit_ir import CircuitIR

c = CircuitIR(3).h(0).t(0).cx(0, 2).h(1).s(1).cz(1, 2)
folded = MatrixEngine().fold_circuit(c, exact=True)
array = exact_unitary(c).to_complex()

# the folded store numbers qubit q as bit q, the array puts qubit 0 highest or lowest
as_folded = [[complex(folded.entry(i, j)) for j in range(8)] for i in range(8)]
flip = [int(format(i, "03b")[::-1], 2) for i in range(8)]
direct = all(abs(as_folded[i][j] - array[i, j]) < 1e-12 for i in range(8) for j in range(8))
reversed_bits = all(abs(as_folded[i][j] - array[flip[i], flip[j]]) < 1e-12 for i in range(8) for j in range(8))

assert direct or reversed_bits
print("64 entries agree")
