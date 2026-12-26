"""Write a program in the typed language where qubits cannot be copied or lost.
A correct Bell program compiles; reusing a consumed qubit is a type error.
"""
from sansqrit import compile_typed

good = """
fn bell(a: qubit, b: qubit) -> (qubit, qubit) {
    a = h(a)
    a, b = cx(a, b)
    return a, b
}
"""
compiled = compile_typed(good, "bell")
assert compiled.circuit.count_ops() == {"H": 1, "CNOT": 1}

bad = good.replace("a, b = cx(a, b)", "a, b = cx(a, a)")
try:
    compile_typed(bad, "bell")
except Exception as error:
    reason = type(error).__name__
else:
    raise AssertionError("cloning must be rejected")
print("cloning rejected with", reason)
