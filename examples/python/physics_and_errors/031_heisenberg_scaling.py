"""Quantum Fisher information of GHZ and product states.

Phase sensitivity with total generator sum Z/2 grows as N^2 for GHZ states and only as N for product states.
"""
import numpy as np
from sansqrit.quantum.circuit_ir import CircuitIR, ghz_circuit
from sansqrit.quantum.info_a7 import quantum_fisher_unitary

n = 5
ones = np.array([bin(i).count("1") for i in range(2 ** n)])
generator = np.diag((n - 2 * ones) / 2)
product = CircuitIR(n)
for q in range(n):
    product.h(q)
ghz_value = quantum_fisher_unitary(ghz_circuit(n).statevector(), generator)
product_value = quantum_fisher_unitary(product.statevector(), generator)
assert abs(ghz_value - n ** 2) < 1e-9
assert abs(product_value - n) < 1e-9
print("GHZ:", round(float(ghz_value), 2), "product:", round(float(product_value), 2))
