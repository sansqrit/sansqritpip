"""Define a gate block as a function in .sq and reuse it in a loop.
The script builds a 12-qubit GHZ chain.
"""
from sansqrit import run_code

source = """
fn chain(q, n) {
    H(q[0])
    for i in range(n - 1) {
        CNOT(q[i], q[i + 1])
    }
}
simulate(12) {
    q = quantum_register(12)
    chain(q, 12)
    support = engine_nnz()
    corr = expectation_zz(q[0], q[11])
}
"""
env = run_code(source)

assert env["support"] == 2
assert abs(env["corr"] - 1.0) < 1e-12
print(env["support"], env["corr"])
