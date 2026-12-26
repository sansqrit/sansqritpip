"""Plugins: real wheels are built and installed with pip into a temporary folder, then found, refused and loaded."""
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

import sansqrit

SRC = str(Path(sansqrit.__file__).resolve().parents[1])
CODE = '''
import os, pathlib
pathlib.Path(os.environ["MARKER"]).open("a").write("{package} imported with " + os.environ.get("MY_SECRET", "") + "\\\\n")
from sansqrit.compiler_passes import CompilerPass
from sansqrit.contracts import FunctionManifest, Plan, Result, ExecutionMode
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.registry import DecisionFunction

class Double(DecisionFunction):
    manifest = FunctionManifest(name="{function}", version="1.0", title="Doubling widget", description="Doubles a number", domain="demo")
    def plan(self, inputs, request):
        return Plan(function=self.manifest.name, function_version="1.0", mode=ExecutionMode.CLASSICAL, solver="arithmetic", baseline_solver=None)
    def execute(self, inputs, request, plan):
        return Result(function=self.manifest.name, status="ok", solution=2 * inputs["x"], objective=2.0 * inputs["x"], feasible=True)

def drop_identity(c):
    out = CircuitIR(c.n_qubits, c.n_clbits, global_phase=c.global_phase)
    for i in c:
        if i.name != "I":
            out.append(i.name, i.qubits, i.params, clbits=i.clbits, condition=i.condition, matrix=i.matrix)
    return out

def plugin():
    return {{"functions": [Double()], "passes": [CompilerPass("{pass_name}", drop_identity)]}}
'''


def install(folder, package="acme_tools", plugin_id="acme.tools", function="acme.double", pass_name="acme.drop_identity", code=CODE, **manifest):
    """Build a wheel by hand and let pip install it."""
    m = {"schema": "sansqrit.plugin/2", "id": plugin_id, "version": "1.0", "api": 1, "functions": [function], "passes": [pass_name], **manifest}
    dist = package.replace("_", "-")
    info = f"{package}-1.0.dist-info"
    files = {f"{package}/__init__.py": code.format(package=package, function=function, pass_name=pass_name), f"{package}/sansqrit_plugin.json": json.dumps(m),
             f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {dist}\nVersion: 1.0\n",
             f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
             f"{info}/entry_points.txt": f"[sansqrit.plugins]\n{package} = {package}:plugin\n"}
    wheel = folder.parent / f"{package}-1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
        z.writestr(f"{info}/RECORD", "".join(f"{n},,\n" for n in [*files, f"{info}/RECORD"]))
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-index", "--no-deps", "--no-compile", "--disable-pip-version-check", "--target", str(folder), str(wheel)],
                   check=True, capture_output=True, timeout=300)


def run(folder, body):
    """Run a caller program in a fresh process that has the plugin folder on its path. Returns (printed JSON, import marker)."""
    marker = folder.parent / "marker.txt"
    marker.unlink(missing_ok=True)
    head = ("import json, sys\nfrom sansqrit.errors import *\nfrom sansqrit.plugins_a23 import PluginManager\nKEY = b'k' * 32\n"
            "def refused(f, *a, **k):\n    try:\n        f(*a, **k)\n    except SansqritError as e:\n        return type(e).__name__ + ': ' + str(e)\n    return 'accepted'\n"
            "m = PluginManager(KEY, unsandboxed_python=True)\n")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([SRC, str(folder)]), "MARKER": str(marker), "MY_SECRET": "s3cret", "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([sys.executable, "-c", head + body], capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1]), marker.read_text() if marker.exists() else ""


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    pytest.importorskip("pip")
    folder = tmp_path_factory.mktemp("plugins") / "site"
    install(folder)
    return folder


def test_unapproved_plugin_is_listed_but_never_runs(site):
    out, marker = run(site, """
rows = [{k: v for k, v in r.items() if k != "_ep"} for r in m.discover()]
print(json.dumps({"rows": rows, "load": refused(m.load, "acme.tools"), "missing": refused(m.load, "no.such"), "log": [e["result"] for e in m.log],
                  "imported": "acme_tools" in sys.modules}))
""")
    (row,) = out["rows"]
    assert row["id"] == "acme.tools" and row["functions"] == ["acme.double"] and not row["approved"] and len(row["digest"]) == 64
    assert out["load"].startswith("SecurityError") and "not approved" in out["load"] and out["missing"].startswith("ValidationError")
    assert marker == "" and not out["imported"] and all(x.startswith("refused") for x in out["log"])


def test_python_plugins_are_off_unless_turned_on(site):
    out, marker = run(site, """
d = m.discover()[0]["digest"]
m.approve("acme.tools", d, approved_by="reviewer")
off = PluginManager(KEY, approvals=list(m.approvals.values()))
print(json.dumps({"load": refused(off.load, "acme.tools"), "loaded": off.loaded, "log": off.log[-1]["result"], "bad": refused(PluginManager, KEY, unsandboxed_python="yes")}))
""")
    assert out["load"].startswith("SecurityError") and "sandbox" in out["load"] and out["loaded"] == {} and out["log"].startswith("refused")
    assert out["bad"].startswith("ValidationError") and marker == ""


def test_approved_plugin_adds_a_function_and_a_pass(site):
    out, marker = run(site, """
import sansqrit as sq
from sansqrit.compiler_passes import PassManager
from sansqrit.quantum import CircuitIR
before = "acme.double" in sq.list_functions()
record = m.approve("acme.tools", m.discover()[0]["digest"], approved_by="reviewer")
later = PluginManager(KEY, approvals=[record], unsandboxed_python=True)  # approvals survive a restart
info = later.load("acme.tools")
c, trace = PassManager([later.passes["acme.drop_identity"]]).run(CircuitIR(2).h(0).append("I", [1]).cx(0, 1))
print(json.dumps({"before": before, "found": [r["name"] for r in sq.search("doubling widget")][:1], "answer": sq.run("acme.double", x=21).solution, "names": [i.name for i in c],
                  "info": info, "again": refused(later.load, "acme.tools"), "replay": later.replay()}))
""")
    assert not out["before"] and out["found"] == ["acme.double"] and out["answer"] == 42 and out["names"] == ["H", "CNOT"]
    assert out["info"]["approved_by"] == "reviewer" and "already loaded" in out["again"]
    assert marker.count("imported") == 1 and out["replay"]["loaded"] == {"acme.tools": out["info"]["digest"]}


def test_forged_approvals_and_edited_logs_are_refused(site):
    out, marker = run(site, """
d = m.discover()[0]["digest"]
good = m.approve("acme.tools", d, approved_by="reviewer")
m.revoke("acme.tools")
log = json.loads(json.dumps(m.log))
edited, cut, swapped = [dict(e) for e in log], log[1:], log[::-1]
edited[0]["by"] = "someone else"
print(json.dumps({
    "wrong key": refused(PluginManager, b"x" * 32, approvals=[good]), "edited": refused(PluginManager, KEY, approvals=[{**good, "digest": "0" * 64}]),
    "unsigned": refused(PluginManager, KEY, approvals=[{k: v for k, v in good.items() if k != "signature"}]),
    "wrong digest": refused(m.approve, "acme.tools", "0" * 64, approved_by="reviewer"), "revoked": refused(m.load, "acme.tools"),
    "edited log": refused(m.replay, edited), "cut log": refused(m.replay, cut), "swapped log": refused(m.replay, swapped)}))
print(json.dumps({"state": m.replay()["approved"], "short": refused(PluginManager, b"short"), "nobody": refused(m.approve, "acme.tools", d, approved_by=" ")}))
""".replace("print(json.dumps({\n", "first = (json.dumps({\n").replace('print(json.dumps({"state"', 'print(json.dumps({"first": json.loads(first), "state"'))
    assert all(v.startswith("SecurityError") for v in out["first"].values()), out["first"]
    assert out["state"] == {} and out["short"].startswith("ValidationError") and out["nobody"].startswith("ValidationError") and marker == ""


@pytest.mark.parametrize("change", ["edit", "plant"])
def test_changed_files_are_refused(tmp_path, change):
    pytest.importorskip("pip")
    folder = tmp_path / "site"
    install(folder)
    record, _ = run(folder, 'print(json.dumps(m.approve("acme.tools", m.discover()[0]["digest"], approved_by="reviewer")))')
    if change == "edit":
        with (folder / "acme_tools" / "__init__.py").open("a") as f:
            f.write("\n# one more line\n")
    else:
        (folder / "acme_tools" / "extra.py").write_text("x = 1\n")  # not listed by the wheel
    out, marker = run(folder, f"m = PluginManager(KEY, approvals=[{record!r}], unsandboxed_python=True)\nprint(json.dumps(refused(m.load, 'acme.tools')))")
    assert out.startswith("SecurityError") and "changed since" in out and marker == ""


def test_duplicate_and_incompatible_plugins_are_refused(tmp_path):
    pytest.importorskip("pip")
    folder = tmp_path / "site"
    install(folder)
    install(folder, package="other_tools")  # the same plugin id again
    install(folder, package="future_tools", plugin_id="future", function="future.f", pass_name="future.p", api=2)
    install(folder, package="wrong_version", plugin_id="wrong", function="wrong.f", pass_name="wrong.p", version="9")
    install(folder, package="clash_tools", plugin_id="clash", function="optimization.knapsack", pass_name="clash.p")
    out, marker = run(folder, """
rows = {r["distribution"]: r["problem"] for r in m.discover()}
clash = [r for r in m.discover() if r["id"] == "clash"][0]
m.approve("clash", clash["digest"], approved_by="reviewer")
print(json.dumps({"rows": rows, "duplicate": refused(m.approve, "acme.tools", "0" * 64, approved_by="r"), "future": refused(m.load, "future"), "clash": refused(m.load, "clash")}))
""")
    assert "claimed by 2" in out["rows"]["acme-tools"] and "claimed by 2" in out["rows"]["other-tools"]
    assert "API 2" in out["rows"]["future-tools"] and "version differs" in out["rows"]["wrong-version"] and out["rows"]["clash-tools"] is None
    assert all(out[k].startswith("ValidationError") for k in ("duplicate", "future", "clash")) and "already exist" in out["clash"] and marker == ""


def test_another_module_of_the_same_name_is_not_imported(tmp_path):
    pytest.importorskip("pip")
    folder = tmp_path / "site"
    install(folder)
    shadow = tmp_path / "shadow"
    shadow.mkdir()
    (shadow / "acme_tools.py").write_text("raise RuntimeError('the wrong module ran')\n")
    out, marker = run(folder, f"""
m.approve("acme.tools", m.discover()[0]["digest"], approved_by="reviewer")
sys.path.insert(0, {str(shadow)!r})
print(json.dumps(refused(m.load, "acme.tools")))
""")
    assert out.startswith("SecurityError") and "would not load the approved files" in out and marker == ""


def test_plugin_must_provide_exactly_what_it_declares(tmp_path):
    pytest.importorskip("pip")
    folder = tmp_path / "site"
    install(folder, functions=["acme.double", "acme.hidden"])
    out, _ = run(folder, """
m.approve("acme.tools", m.discover()[0]["digest"], approved_by="reviewer")
import sansqrit as sq
print(json.dumps({"load": refused(m.load, "acme.tools"), "registered": "acme.double" in sq.list_functions(), "passes": list(m.passes)}))
""")
    assert "exactly what its manifest declares" in out["load"] and not out["registered"] and out["passes"] == []

GOOD = {"acme.double": {"inputs": {"x": 21}, "solution": 42},
        "acme.drop_identity": {"supports": ["Clifford gates", "measurement at the end", "condition on one bit", "global phase", "custom unitary", "free parameters"]}}
CHECK = 'm.approve("acme.tools", m.discover()[0]["digest"], approved_by="reviewer")\nm.load("acme.tools")\nr = m.conformance("acme.tools")\nprint(json.dumps({"r": r, "replay": m.replay(), "last": m.log[-1]}))'


def test_conforming_plugin(tmp_path):
    pytest.importorskip("pip")
    folder = tmp_path / "site"
    install(folder, contracts=GOOD)
    out, _ = run(folder, CHECK)
    assert out["r"]["conforms"], out["r"]["checks"]
    assert len(out["r"]["checks"]) >= 8 and out["last"]["action"] == "conformance" and list(out["replay"]["loaded"]) == ["acme.tools"]


def test_false_claims_do_not_conform(tmp_path):
    """A wrong answer, an invented construct, a pass that loses the global phase, and a missing contract."""
    pytest.importorskip("pip")
    folder = tmp_path / "site"
    wrong = {"acme.double": {"inputs": {"x": 21}, "solution": 43}, "acme.drop_identity": {"supports": ["global phase", "time travel", "reset"]}}
    install(folder, contracts=wrong, code=CODE.replace(", global_phase=c.global_phase", ""))
    out, _ = run(folder, CHECK)
    bad = {c["check"]: c["problem"] for c in out["r"]["checks"] if not c["ok"]}
    assert not out["r"]["conforms"] and "no such construct" in bad["supports time travel"] and "meaning" in bad["supports global phase"]
    assert "contract says 43" in bad["mode classical"] and "supports reset" not in bad and out["last"]["result"] == "failed"
    folder = tmp_path / "second"
    install(folder)
    out, _ = run(folder, CHECK)
    assert not out["r"]["conforms"] and all("needs a contract" in c["problem"] for c in out["r"]["checks"])


def test_manager_in_this_process():
    """Looking for plugins runs nothing, and an unknown or unapproved plugin is neither loaded nor checked."""
    from sansqrit.errors import SansqritError
    from sansqrit.plugins_a23 import PluginManager
    m = PluginManager(b"k" * 32)
    before = set(sys.modules)
    rows = m.discover()
    assert isinstance(rows, list) and all({"id", "distribution", "problem"} <= set(r) for r in rows)
    assert not any(name.startswith("acme") for name in set(sys.modules) - before)
    for call in (m.load, m.conformance):
        with pytest.raises(SansqritError):
            call("nobody.here")
