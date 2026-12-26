"""The Fourier matrix of size 6 is exactly unitary.

Structure used: a size that is not a power of two, entries in a cyclotomic field.
"""
from sansqrit.exactforms_a35 import cyclo_product, fourier

f = fourier(6)
dagger = [[f[j][i].conjugate() for j in range(6)] for i in range(6)]
product = cyclo_product(f, dagger)

assert all(product[i][j] == (1 if i == j else 0) for i in range(6) for j in range(6))
assert abs(complex(f[1][1]) - complex(0.5, 3**0.5 / 2) / 6**0.5) < 1e-12
print("F6 times its adjoint is the identity")
