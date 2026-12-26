"""Decoy states defeat the photon-number-splitting attack.

With weak pulses of several strengths the single-photon clicks can be bounded from below.
"""
from sansqrit.qkd_a34 import decoy_bb84, fibre, photon_splitting

honest = fibre(0.05)
attacked = photon_splitting(honest, 0.5)
fair = decoy_bb84(honest, seed=None)
under_attack = decoy_bb84(attacked, seed=None)

assert fair["single_clicks_at_least"] <= fair["true_single_clicks"]
assert fair["secret_rate"] > fair["without_decoy"]
assert abs(fair["clicks"] - under_attack["clicks"]) < 1e-6  # the signal alone looks the same
assert under_attack["secret_rate"] == 0.0
print("secret rate %.5f honest, %.5f under attack" % (fair["secret_rate"], under_attack["secret_rate"]))
