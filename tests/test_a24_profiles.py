"""Base and adaptive profiles: what each refuses, and postponed measurements."""
import pytest

import sansqrit as sq
from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from sansqrit.frames_a24 import _close, _distribution
from sansqrit.profiles_a24 import ADAPTIVE, BASE, Profile, lower_to_profile, profile_problems
from test_a24_rewrites import random_dynamic, teleport


def test_base_refuses_what_adaptive_allows():
    c = teleport().measure(2, 2)
    assert profile_problems(c, ADAPTIVE) == [] and lower_to_profile(c, ADAPTIVE)[0].to_dict() == c.to_dict()
    with pytest.raises(ValidationError, match="waits for bit 1") as e:
        lower_to_profile(c, BASE)
    assert len(e.value.details["problems"]) == 2
    for c, text in ((sq.CircuitIR(1, 1).h(0).reset(0).measure(0, 0), "no reset"), (sq.CircuitIR(1, 1).measure(0, 0).x(0), "after its measurement"), (sq.CircuitIR(2, 1).measure(0, 0).measure(1, 0), "recorded twice")):
        assert any(text in p for p in profile_problems(c)) and not profile_problems(c, ADAPTIVE)


def test_partly_adaptive_targets_support_only_what_they_declare():
    no_feedback = Profile("measure and reset", True, True, False)
    assert not profile_problems(sq.CircuitIR(1, 1).measure(0, 0).reset(0).x(0), no_feedback)
    assert len(profile_problems(teleport(), no_feedback)) == 2


def test_postponed_measurements_keep_the_outcomes():
    c = teleport().measure(2, 2)
    out, r = lower_to_profile(c, BASE, postpone=True)
    assert r["verified"] is True and r["qubits"] == [3, 6] and not profile_problems(out)
    checked = 0
    for seed in range(30):
        c = random_dynamic(seed, False)
        out, r = lower_to_profile(c, BASE, postpone=True)
        assert not profile_problems(out) and all(i.condition is None and i.name != "reset" for i in out)
        if out.n_qubits <= 14:
            assert r["verified"] is True and _close(_distribution(c), _distribution(out))
            checked += 1
    assert checked >= 20


def test_both_ways_to_compute_probabilities_agree():
    """The state-vector shortcut and the branch-by-branch method, on the same circuits."""
    from sansqrit.noise_a11 import NoiseModel, exact_noisy
    for seed in range(8):
        small = random_dynamic(seed, False)
        flat, _ = lower_to_profile(small, BASE, postpone=True, verify=False)
        wide = sq.CircuitIR(max(7, flat.n_qubits), flat.n_clbits).compose(flat)
        want = exact_noisy(small, NoiseModel(calibration_id="none"), max_branches=1 << 12, max_work=40_000_000)["probabilities"]
        assert _close(_distribution(wide), want)


def test_a_circuit_that_fits_is_not_changed_and_limits_hold():
    c = sq.CircuitIR(2, 2).h(0).cx(0, 1).measure([0, 1], [0, 1])
    out, r = lower_to_profile(c, BASE, postpone=True)
    assert out.to_dict() == c.to_dict() and r["obstacles_removed"] == 0
    with pytest.raises(ResourceLimitExceeded):
        lower_to_profile(teleport(), Profile("small", max_qubits=4), postpone=True)
    with pytest.raises(FeatureNotAvailableError):
        lower_to_profile(sq.CircuitIR(2, 2).measure(0, 0).append("measure", [1], clbits=[1], condition=(0, 1)), BASE, postpone=True)
