"""Device snapshot, capability manifest, used time and the suppression comparison, against the local stand-in for IBM."""
import copy
import re

import numpy as np
import pytest

from sansqrit.errors import ResourceLimitExceeded, ValidationError, VerificationError
from sansqrit.ibm_a32 import IBMQuantumError
from sansqrit.ibm_a47 import capability_manifest, compare_suppression, correct_readout, device_of, distance, measured_qubits, snapshot, used
from tests.test_a32_ibm import bell, ibm, no_account  # noqa: F401  (fixtures)


def test_a_snapshot_gives_the_same_device_and_cannot_be_changed(ibm, tmp_path):  # noqa: F811
    client = ibm.connect(tmp_path)
    taken = snapshot(client, "test_heron")
    assert device_of(taken) == client.device("test_heron")
    changed = copy.deepcopy(taken)
    changed["properties"]["qubits"][0][0]["value"] = 0.5
    for bad in (changed, {**taken, "device": "other"}):
        with pytest.raises(VerificationError):
            device_of(bad)
    with pytest.raises(ValidationError):
        device_of({"schema": "other"})
    with pytest.raises(ValidationError):
        snapshot(client, "../jobs")


def test_the_manifest_states_what_the_device_has(ibm, tmp_path):  # noqa: F811
    client = ibm.connect(tmp_path)
    taken = snapshot(client, "test_eagle")
    m, d = capability_manifest(taken), device_of(taken)
    assert (m["device"], m["two_qubit_gate"], m["qubits"], m["working_qubits"], m["links"]) == ("test_eagle", "ecr", d.qubits, len(d.readout), len(d.links))
    assert m["snapshot_sha256"] == taken["sha256"] and m == capability_manifest(taken) and m["suppression"] == ["decoupling", "twirling"]


def test_readout_correction_recovers_a_known_distribution():
    true, errors = np.array([0.5, 0.0, 0.0, 0.5]), [0.1, 0.03]  # |00> and |11>, bit 0 read wrong one time in ten
    mix = [np.array([[1 - e, e], [e, 1 - e]]) for e in errors]
    seen = np.kron(mix[1], mix[0]) @ true
    counts = {format(i, "02b"): int(round(x * 10**7)) for i, x in enumerate(seen)}
    got = correct_readout(counts, errors)
    assert distance(got, {"00": 0.5, "11": 0.5}) < 1e-5 and distance(counts, {"00": 0.5, "11": 0.5}) > 0.1
    one = correct_readout({"01": 900, "00": 100}, [0.1, 0.0])  # only bit 0, the rightmost letter, is corrected
    assert set(one) == {"01"} and one["01"] == pytest.approx(1.0)
    with pytest.raises(ResourceLimitExceeded):
        correct_readout({"0" * 13: 1}, [0.1] * 13)
    for counts, rates in (({"0": 1}, [0.5]), ({"00": 1}, [0.1]), ({"0": 0}, [0.1])):
        with pytest.raises(ValidationError):
            correct_readout(counts, rates)


def test_used_time_is_what_ibm_counted(ibm, tmp_path):  # noqa: F811
    client = ibm.connect(tmp_path)
    job = client.submit(bell(), backend="test_small", shots=100)["job"]
    client.result(job)
    assert used(client, job)["quantum_seconds"] == 2.0 and sorted(set(measured_qubits(client, job))) == sorted(measured_qubits(client, job))
    with pytest.raises(ValidationError):
        used(client, "job99")
    ibm.plan.append(("GET", r"/api/v1/jobs/.*/metrics", 200, {"usage": {}}))
    with pytest.raises(IBMQuantumError):
        used(client, job)


def test_two_jobs_are_compared_raw_and_corrected(ibm, tmp_path):  # noqa: F811
    client = ibm.connect(tmp_path)
    ideal = {"00": 0.5, "11": 0.5}
    out = compare_suppression(client, bell(), backend="test_small", shots=500, ideal=ideal)
    raw, better = out["runs"]["raw"], out["runs"]["suppressed"]
    assert raw["job"] != better["job"] and sum(raw["counts"].values()) == 500 and raw["quantum_seconds"] == 2.0
    assert raw["distance_from_ideal"] == pytest.approx(distance(raw["counts"], ideal)) and raw["corrected_distance_from_ideal"] is not None
    options = [ibm.jobs[r["job"]]["body"]["params"]["options"] for r in (raw, better)]
    assert options[0] == {} and options[1] != {}
    with pytest.raises(ValidationError):
        compare_suppression(client, bell(), backend="test_small", suppress=())
    assert re.fullmatch(r"sansqrit\.ibm-suppression/1", out["schema"])
