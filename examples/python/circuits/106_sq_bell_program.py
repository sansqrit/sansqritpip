"""Run a Bell program written in the .sq language.
The environment returned by run_code holds the variables of the script.
"""
from sansqrit import run_code

source = """
simulate(2) {
    q = quantum_register(2)
    H(q[0])
    CNOT(q[0], q[1])
    p = probabilities()
}
"""
env = run_code(source)

assert set(env["p"]) == {"00", "11"}
assert abs(env["p"]["00"] - 0.5) < 1e-12
print(env["p"])
