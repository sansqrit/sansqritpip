"""4096 samples of a sine as a chain of small arrays.

Structure used: a sine of equally spaced points has rank 2 at every cut.
"""
import numpy as np
from sansqrit.tensor_tools import reconstruct_train, tensor_train

v = np.sin(0.01 * np.arange(4096))
cores, info = tensor_train(v.reshape((2,) * 12), max_rank=4, relative_tol=1e-10)

assert max(info["ranks"]) == 2
assert info["stored_entries"] < 100
assert np.allclose(reconstruct_train(cores).ravel(), v)
print("stored:", info["stored_entries"], "of", v.size)
