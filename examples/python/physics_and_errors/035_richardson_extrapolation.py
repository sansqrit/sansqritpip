"""Zero-noise extrapolation of measurements that follow a known polynomial.

With data from a quadratic in the noise scale, a degree-two fit returns the value at zero exactly.
"""
from sansqrit.quantum.advanced import zero_noise_extrapolation

scales = [1, 2, 3, 4]
values = [0.9 - 0.15 * s + 0.01 * s * s for s in scales]
quadratic = zero_noise_extrapolation(scales, values, degree=2)
linear = zero_noise_extrapolation(scales, values, degree=1)
assert abs(quadratic["estimate"] - 0.9) < 1e-10
assert abs(linear["estimate"] - 0.9) > 0.01
print("quadratic:", round(quadratic["estimate"], 6), "linear:", round(linear["estimate"], 6))
