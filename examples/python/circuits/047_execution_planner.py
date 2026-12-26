"""Ask the planner which engine it would use and why.
A Clifford circuit on 200 qubits can be answered without a dense vector.
"""
from sansqrit import CircuitIR, execute_circuit, plan_execution

c = CircuitIR(200).h(0)
for q in range(199):
    c.cx(q, q + 1)
plan = plan_execution(c, "expectation", observable={0: "Z", 199: "Z"})
answer = execute_circuit(c, "expectation", observable={0: "Z", 199: "Z"})

assert plan.exact and "dense" in plan.refused
assert answer.value == 1.0
print(answer.plan.engine)
