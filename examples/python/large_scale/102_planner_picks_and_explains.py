"""The planner chooses a simulator from the circuit and says why.

Structure used: Clifford gates on many qubits need only a tableau.
"""
from sansqrit.planner_a31 import execute, plan_execution
from sansqrit.quantum.circuit_ir import CircuitIR, ghz_circuit

plan = plan_execution(ghz_circuit(100), "counts", shots=50, seed=1)
answer = execute(ghz_circuit(100), "counts", shots=50, seed=1)
small = plan_execution(CircuitIR(3).h(0).t(0).cx(0, 1), "state")

assert plan.engine == "stabilizer" and plan.exact
assert set(answer.value) <= {"0" * 100, "1" * 100} and sum(answer.value.values()) == 50
assert small.engine != "stabilizer"
assert "stabilizer" in plan.explain()
print(plan.engine, "/", small.engine)
