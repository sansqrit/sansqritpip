"""Interactive circuits, starter notebooks and demos."""
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import pytest

import sansqrit as sq
from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from sansqrit.quantum import Parameter, PauliSum

ROOT = Path(os.environ.get("SANSQRIT_SOURCE_TREE") or Path(__file__).resolve().parents[1])
Z0 = PauliSum(2, {"ZI": 1.0})


def turned():
    return sq.CircuitIR(2).ry(Parameter("theta"), 0).cx(0, 1)


def test_a_change_binds_the_circuit_and_runs_it_again():
    view = sq.explore(turned(), {"theta": (0.0, math.pi, 0.0)}, observable=Z0, shots=500)
    assert view.result["probabilities"] == {"00": 1.0} and view.result["counts"] == {"00": 500} and view.runs == 1
    for angle in (0.3, 1.7, math.pi):
        r = view.set(theta=angle)
        assert r["expectation"] == pytest.approx(math.cos(angle)) and r["values"] == {"theta": angle} and sum(r["counts"].values()) == 500
        assert r["probabilities"].get("11", 0) == pytest.approx(math.sin(angle / 2) ** 2)
        assert view.circuit.is_bound()
    assert view.runs == 4 and turned().num_parameters == 1


def test_a_run_above_the_limits_is_refused_before_it_starts():
    made = []

    def build(qubits, layers):
        c = sq.CircuitIR(qubits)
        for _ in range(layers):
            for q in range(qubits):
                c.h(q)
        made.append(c)
        return c
    view = sq.explore(build, {"qubits": (1, 40, 2), "layers": (1, 5000, 2)}, max_qubits=6, max_operations=100)
    assert view.result["probabilities"] == pytest.approx({"00": 1.0})
    assert view.set(qubits=40) is None and "40 qubits" in view.message and view.runs == 1 and view.result is None
    assert "Not run" in view.html() and "probabilities" not in view.html()
    assert view.set(qubits=4, layers=5000) is None and "20000 operations" in view.message
    assert view.set(layers=1)["probabilities"]["0000"] == pytest.approx(1 / 16) and view.message == ""
    for bad in ({"max_qubits": 21}, {"max_qubits": 0}, {"shots": -1}, {"max_operations": 10 ** 9}):
        with pytest.raises(ResourceLimitExceeded):
            sq.explore(turned(), **bad)


def test_wrong_controls_and_values_are_refused():
    for controls in ({"phi": (0, 1)}, {"theta": (1, 0)}, {"theta": (0, 1, 2)}, {"theta": 3}, {"theta": (0, float("nan"))}, {"theta": []}):
        with pytest.raises(ValidationError):
            sq.explore(turned(), controls)
    view = sq.explore(turned(), {"theta": (0.0, 1.0)})
    for values in ({"theta": 2}, {"other": 1}, {"theta": "x"}):
        with pytest.raises(ValidationError):
            view.set(**values)
    assert view.values == {"theta": 0.0}
    middle = sq.explore(lambda: sq.CircuitIR(1, 1).h(0).measure(0, 0).h(0))
    assert middle.result is None and "end only" in middle.message
    choice = sq.explore(lambda gate: getattr(sq.CircuitIR(1), gate)(0), {"gate": ["x", "h"]})
    assert choice.result["probabilities"] == {"1": 1.0} and len(choice.set(gate="h")["probabilities"]) == 2


def test_text_in_the_display_is_escaped():
    def build():
        raise ValidationError("<script>alert(1)</script>")
    assert "<script>" not in sq.explore(build).html()
    svg = turned()._repr_svg_()
    assert svg.startswith("<svg") and sq.CircuitIR(60).h(0)._repr_svg_() is None


def test_moving_the_slider_reruns_the_circuit():
    if importlib.util.find_spec("ipywidgets") is None:
        with pytest.raises(FeatureNotAvailableError, match="notebook"):
            sq.explore(turned()).widget
        pytest.skip("ipywidgets is not installed; its absence is reported correctly")
    view = sq.explore(turned(), {"theta": (0.0, math.pi, 0.0)}, observable=Z0)
    box, before = view.widget, view._view.value
    view.inputs["theta"].value = 1.0
    assert view.runs == 2 and view.result["expectation"] == pytest.approx(math.cos(1.0)) and view._view.value != before
    assert view.inputs["theta"].continuous_update is False and len(box.children) == 2


@pytest.fixture(scope="module")
def demos():
    if not (ROOT / "tools/run_demos.py").exists():
        pytest.skip("needs the source tree")
    spec = importlib.util.spec_from_file_location("run_demos", ROOT / "tools/run_demos.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_demos"] = module
    spec.loader.exec_module(module)
    return module


def test_notebook_files_match_their_source(demos):
    assert demos.stale() == [] and len(demos.NOTEBOOKS) == 8


def test_code_of_every_starter_notebook_runs(demos, tmp_path, monkeypatch, capsys):
    """Without Jupyter; tools/run_demos.py runs the same files in a real kernel."""
    pytest.importorskip("ortools")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SANSQRIT_WORKSPACE", str(tmp_path))
    for name in demos.NOTEBOOKS:
        if name.startswith("08") and importlib.util.find_spec("ipywidgets") is None:
            continue
        space = {}
        for cell in json.loads((demos.FOLDER / f"{name}.ipynb").read_text(encoding="utf-8"))["cells"]:
            if cell["cell_type"] == "code":
                exec(compile("".join(cell["source"]), name, "exec"), space)
        lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
        assert all(any(line.startswith(w) for line in lines) for w in ("executed:", "baseline:")), name
