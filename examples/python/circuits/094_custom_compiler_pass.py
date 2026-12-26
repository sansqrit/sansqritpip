"""Write your own compiler pass and run it in a PassManager.
The pass drops rotations by zero and leaves the meaning unchanged.
"""
import numpy as np
from sansqrit import CircuitIR, CompilerPass, PassManager

def drop_zero(c):
    out = c.copy()
    out.instructions = [i for i in c if not (i.name in ("Rx", "Ry", "Rz") and i.numeric_params() == (0.0,))]
    return out

c = CircuitIR(2).rx(0.0, 0).h(0).rz(0.0, 1).cx(0, 1).ry(0.4, 1)
out, log = PassManager([CompilerPass("drop_zero", drop_zero)]).run(c)
assert log[0]["pass"] == "drop_zero" and (log[0]["before"], log[0]["after"]) == (5, 3)

assert len(out) == 3
assert np.allclose(out.unitary_matrix(), c.unitary_matrix())
print(out.count_ops())
