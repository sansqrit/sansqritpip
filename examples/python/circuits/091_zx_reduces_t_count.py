"""Use the ZX calculus to merge T gates that sit far apart.
Two T gates on the same parity become one S gate.
"""
from sansqrit import CircuitIR, zx_optimize
from sansqrit.quantum.simulator import equivalent

c = CircuitIR(2).t(0).cx(1, 0).cx(1, 0).t(0).h(1).cx(0, 1)
result = zx_optimize(c)

assert equivalent(result.circuit, c)
t_count = sum(n for name, n in result.circuit.count_ops().items() if name in ("T", "Tdg"))
assert t_count == 0
print(result.circuit.count_ops())
