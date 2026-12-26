"""Exchange detector error models as text.

Repeat blocks and detector shifts are expanded, and writing then reading keeps the matrices.
"""
import numpy as np
from sansqrit.qec_a22 import DetectorModel

text = """
error(0.01) D0 L0
repeat 3 {
    error(0.02) D0 D1
    shift_detectors 1
}
error(0.03) D0
"""
model = DetectorModel.parse(text)
h, l, p = model.arrays()
assert model.detectors == 4 and model.observables == 1
assert np.array_equal(h, [[1, 1, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 1, 1]])
again = DetectorModel.parse(model.text()).arrays()
assert all(np.allclose(a, b) for a, b in zip((h, l, p), again))
print(model.text().strip())
