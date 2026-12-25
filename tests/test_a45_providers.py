"""CMP-126, V2-153, V2-152, GL-109: CUDA-Q kernels, Azure submission and resource estimates."""
import inspect
import json
import math
import os
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from sansqrit.circuit import Circuit
from sansqrit.errors import ExecutionModeError, FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from sansqrit.providers_a45 import cudaq_source, estimate_resources, ionq_input, run_cudaq, submit_azure


def every_gate():
    c = Circuit(3)
    for q in range(3):
        c.add("H", q).add("Rz", q, params=[0.3 * (q + 1)]).add("Ry", q, params=[0.7])
    for name in ("X", "Y", "Z", "S", "Sdg", "T", "Tdg", "SX", "SXdg", "I"):
        c.add(name, 0).add("H", 1).add(name, 1)
    c.add("Rx", 2, params=[1.1]).add("Phase", 2, params=[0.4]).add("U1", 0, params=[0.2])
    c.add("U2", 1, params=[0.5, 0.6]).add("U3", 2, params=[0.7, 0.8, 0.9])
    for name in ("CNOT", "CY", "CZ", "CH", "SWAP"):
        c.add(name, 0, 2).add("Ry", 1, params=[0.3])
    for name in ("CRx", "CRy", "CRz", "CP", "RXX", "RYY", "RZZ"):
        c.add(name, 2, 1, params=[0.9]).add("H", 0)
    return c.add("Toffoli", 0, 1, 2).add("CCZ", 2, 0, 1).add("Fredkin", 1, 0, 2)


def state(c):
    engine = c.run()
    out = np.zeros(1 << c.n_qubits, dtype=complex)
    for k, a in engine.state.amplitudes.items():
        out[int(k)] = a
    return out


def test_kernel_source_in_both_languages():
    c = Circuit(3).H(0).CNOT(0, 1).add("Sdg", 2).add("Toffoli", 0, 1, 2).add("CRz", 0, 2, params=[0.5])
    python, cpp = cudaq_source(c), cudaq_source(c, "cpp")
    compile(python, "k", "exec")
    for piece in ("h(q[0])", "x.ctrl(q[0], q[1])", "s.adj(q[2])", "x.ctrl(q[0], q[1], q[2])", "rz.ctrl(0.5, q[0], q[2])", "mz(q)", "cudaq.qvector(3)"):
        assert piece in python, piece
    for piece in ("x<cudaq::ctrl>(q[0], q[1]);", "s<cudaq::adj>(q[2]);", "rz<cudaq::ctrl>(0.5, q[0], q[2]);", "mz(q);", "__qpu__", "int main()"):
        assert piece in cpp, piece
    assert "mz" not in cudaq_source(c, measure=False)
    with pytest.raises(FeatureNotAvailableError):
        cudaq_source(Circuit(2).add("ECR", 0, 1))
    with pytest.raises(ValidationError):
        cudaq_source(c, "rust")
    with pytest.raises(ValidationError):
        cudaq_source(Circuit(1).add("Rz", 0, params=[float("nan")]))
    with pytest.raises(ExecutionModeError):
        run_cudaq(c, target="somewhere")
    with pytest.raises(ResourceLimitExceeded):
        run_cudaq(Circuit(30).H(0), shots=10)


def test_cudaq_agrees_with_sansqrit():
    if not os.environ.get("SANSQRIT_REQUIRE_CUDAQ"):
        pytest.importorskip("cudaq")
    c = every_gate()
    got = np.array(run_cudaq(c)["amplitudes"])
    assert np.max(np.abs(got - state(c))) < 1e-6
    asymmetric = Circuit(3).X(0)
    assert run_cudaq(asymmetric, shots=50)["counts"] == {"001": 50}
    counts = run_cudaq(Circuit(2).H(0).CNOT(0, 1), shots=2000, seed=3)["counts"]
    assert set(counts) == {"00", "11"} and abs(counts["00"] - 1000) < 150
    with pytest.raises(ExecutionModeError):
        run_cudaq(asymmetric, shots=1, target="nvidia")


def test_the_cpp_kernel_compiles_and_runs(tmp_path):
    compiler = shutil.which("nvq++")
    if not compiler:
        if os.environ.get("SANSQRIT_REQUIRE_NVQPP"):
            pytest.fail("nvq++ is not there")
        pytest.skip("nvq++ is not installed")
    (tmp_path / "k.cpp").write_text(cudaq_source(Circuit(3).X(0).H(1).CNOT(1, 2), "cpp"))
    subprocess.run([compiler, "k.cpp", "-o", "k"], cwd=tmp_path, check=True, timeout=600)
    out = subprocess.run([str(tmp_path / "k")], cwd=tmp_path, capture_output=True, text=True, check=True, timeout=600).stdout
    counts = dict((bits, int(n)) for bits, n in (line.split() for line in out.split("\n") if line.strip()))
    assert set(counts) == {"100", "111"} and sum(counts.values()) == 1000  # C++ lists qubit 0 first


class Job:
    def __init__(self, results, status="Succeeded"):
        self.id, self.details, self._results = "job-1", SimpleNamespace(status=status), results

    def wait_until_completed(self, timeout_secs=None):
        pass

    def get_results(self):
        return self._results


class Target:
    """A stand-in for a target of a workspace; the real SDK classes are used below."""

    def __init__(self, name, results, status="Succeeded"):
        self.name, self.sent, self._job = name, None, Job(results, status)

    def submit(self, **sent):
        self.sent = sent
        return self._job


def test_azure_submission_with_a_stand_in():
    bell = Circuit(2).H(0).CNOT(0, 1)
    ionq = Target("ionq.simulator", {"histogram": {"0": 0.5, "3": 0.5}})
    got = submit_azure(bell, ionq, shots=100)
    assert got["counts"] == {"00": 50, "11": 50} and ionq.sent["input_data_format"] == "ionq.circuit.v1"
    assert ionq.sent["input_data"] == {"qubits": 2, "circuit": [{"gate": "h", "target": 0}, {"gate": "cnot", "control": 0, "target": 1}]}
    quantinuum = Target("quantinuum.sim.h1-1sc", {"c": ["00", "11", "11"]})
    assert submit_azure(bell, quantinuum, shots=3)["counts"] == {"00": 1, "11": 2}
    assert quantinuum.sent["input_data"].startswith("OPENQASM 2.0") and "measure" in quantinuum.sent["input_data"]
    with pytest.raises(ExecutionModeError):
        submit_azure(bell, Target("ionq.qpu", {}, status="Failed"))
    with pytest.raises(FeatureNotAvailableError):
        submit_azure(bell, Target("rigetti.sim.qvm", {}))
    with pytest.raises(FeatureNotAvailableError):
        ionq_input(Circuit(2).add("CZ", 0, 1))
    with pytest.raises(ValidationError):
        submit_azure(bell, ionq, shots=0)


def test_submission_through_the_real_azure_sdk(monkeypatch):
    """The SDK's own target classes and submit method; only the workspace and the upload of the job are replaced."""
    ionq = pytest.importorskip("azure.quantum.target.ionq")
    quantinuum = pytest.importorskip("azure.quantum.target.quantinuum")
    jobs = pytest.importorskip("azure.quantum.job.job")
    bell = Circuit(2).H(0).CNOT(0, 1)

    class Workspace:
        def append_user_agent(self, value):
            pass

    for cls, results, form in ((ionq.IonQ, {"histogram": {"0": 0.5, "3": 0.5}}, "ionq.circuit.v1"), (quantinuum.Quantinuum, {"c": ["00", "11"]}, "honeywell.openqasm.v1")):
        sent = {}

        class Upload:
            @classmethod
            def from_input_data(cls, **given):
                sent.update(given)
                return Job(results, "Succeeded")

        target = cls(workspace=Workspace())
        monkeypatch.setattr(cls, "_get_job_class", classmethod(lambda c: Upload))
        got = submit_azure(bell, target, shots=2)
        assert got["counts"] == {"00": 1, "11": 1} and sent["input_data_format"] == form and sent["input_params"]["shots"] == 2
        assert sent["target"] == target.name and sent["name"] == "sansqrit"
        if form == "ionq.circuit.v1":
            assert json.loads(sent["input_data"]) == ionq_input(bell)
        else:
            assert sent["input_data"].decode().startswith("OPENQASM 2.0")
    assert "timeout_secs" in inspect.signature(jobs.Job.wait_until_completed).parameters and hasattr(jobs.Job, "get_results")

def test_resource_estimates_against_known_counts():
    try:
        import qdk  # noqa: F401
    except ImportError:
        pytest.importorskip("qsharp")
    c = Circuit(3).H(0).T(1).add("Tdg", 2).add("Toffoli", 0, 1, 2).add("CCZ", 0, 1, 2).add("Rz", 2, params=[0.3]).CNOT(0, 1)
    got = estimate_resources(c)
    logical = got["logical"]
    assert logical["numQubits"] == 3 and logical["tCount"] == 2 and logical["rotationCount"] == 1
    assert logical["cczCount"] == 2 and logical["measurementCount"] == 3
    assert [r["hardware"] for r in got["physical"]] == ["qubit_gate_ns_e3", "qubit_gate_ns_e4", "qubit_maj_ns_e6"]
    assert got["range"]["physical_qubits"][0] < got["range"]["physical_qubits"][1]
    better = estimate_resources(c, hardware=("qubit_gate_ns_e4",))["physical"][0]
    worse = estimate_resources(c, hardware=("qubit_gate_ns_e3",))["physical"][0]
    assert better["code_distance"] < worse["code_distance"]
    for bad in (dict(error_budget=0), dict(hardware=()), dict(hardware=("nothing",))):
        with pytest.raises(ValidationError):
            estimate_resources(c, **bad)
    with pytest.raises(ValidationError):
        estimate_resources(Circuit(1))
