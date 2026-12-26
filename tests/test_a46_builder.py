"""G-22 / NEW-011: the engine the visual builder calls."""
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

import sansqrit
from sansqrit import builder_a46 as b


def test_bell_pair_and_order_of_controls():
    out = b.run({"qubits": 2, "amplitudes": [[0, 1, 0]], "ops": [["h", [0], []], ["cnot", [0, 1], []]]})
    assert [a[0] for a in out["amplitudes"]] == [0, 3]
    assert np.allclose([a[1] for a in out["amplitudes"]], 2**-0.5)
    out = b.run({"qubits": 2, "amplitudes": [[1, 1, 0]], "ops": [["CNOT", [0, 1], []]]})
    assert out["amplitudes"] == [[3, 1.0, 0.0]]  # the first qubit is the control


@pytest.mark.parametrize("request_", [
    {"qubits": 25, "amplitudes": [], "ops": []},
    {"qubits": 2, "amplitudes": [[4, 1, 0]], "ops": []},
    {"qubits": 2, "amplitudes": [[0, 1, 0]], "ops": [["nope", [0], []]]},
    {"qubits": 2, "amplitudes": [[0, 1, 0]], "ops": [["CNOT", [0, 0], []]]},
    {"qubits": 2, "amplitudes": [[0, 1, 0]], "ops": [["CNOT", [0], []]]},
    {"qubits": 2, "amplitudes": [[0, 1, 0]], "ops": [["H", [2], []]]},
])
def test_bad_requests_are_refused(request_):
    assert "error" in b.answer(json.dumps(request_))


def test_one_process_answers_one_line_per_request():
    lines = [json.dumps({"qubits": 1, "amplitudes": [[0, 1, 0]], "ops": [["X", [0], []]]}), "not json"]
    env = {**os.environ, "PYTHONPATH": str(pathlib.Path(sansqrit.__file__).resolve().parents[1])}
    done = subprocess.run([sys.executable, "-m", "sansqrit.builder_a46", "--serve"], input="\n".join(lines) + "\n", capture_output=True,
                          text=True, timeout=300, env=env)
    first, second = (json.loads(x) for x in done.stdout.splitlines())
    assert first["amplitudes"] == [[1, 1.0, 0.0]] and "error" in second and done.returncode == 0
