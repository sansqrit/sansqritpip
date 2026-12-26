"""V2-184: problems and definitions for .sq files, the editor process, and the extension in a real VS Code when asked."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import sansqrit
from sansqrit.dsl import run_code
from sansqrit.editor_a44 import check_source, find_definition, install_extension
from sansqrit.errors import ResourceLimitExceeded, ValidationError

PACKAGE = Path(sansqrit.__file__).parent

GOOD = """# Bell state
fn entangle(a, b) {
    H(a)
    CNOT(a, b)
}
simulate(3) {
    let q = quantum_register(3)
    let angle = PI / 2
    entangle(q[0], q[1])
    for i in range(2) {
        CZ(q[i], q[i + 1])
        Rz(q[i], angle * i)
    }
    print(f"{angle}: q[9] theta {probabilities(q)}")
}
"""


def messages(source):
    return [(p["line"], p["code"], p["message"]) for p in check_source(source)]


def test_a_good_program_has_no_problems_and_runs():
    assert check_source(GOOD) == []
    run_code(GOOD)


def test_no_shipped_example_is_reported():
    wrong = {}
    for path in sorted((PACKAGE / "examples").glob("*.sq")):
        found = [p for p in check_source(path.read_text(encoding="utf-8")) if p["severity"] == "error"]
        if found:
            wrong[path.name] = found[:2]
    assert not wrong, wrong


@pytest.mark.parametrize("body, code, word", [
    ("let q = quantum_register(2)\nH(q[2])", "wire", "q[2]"),
    ("let q = quantum_register(2)\nH(q[-1])", "wire", "q[-1]"),
    ("let q = quantum_register(3)\nfor i in range(3) {\n CNOT(q[i], q[i + 1])\n}", "wire", "q[3]"),
    ("H(5)", "wire", "qubit 5"),
    ("let n = 4\nlet q = quantum_register(n)", "wire", "only 2"),
    ("let q = quantum_register(2)\nCNOT(q[0], q[0])", "wire", "same qubit"),
    ("CZ(1, 1)", "wire", "same qubit"),
    ("let q = quantum_register(2)\nCNOT(q[0])", "arguments", "takes 2"),
    ("let q = quantum_register(2)\nRx(q[0])", "arguments", "angle"),
    ("let q = quantum_register(2)\nRx(q[0], theta)", "unbound", "'theta'"),
    ("let q = quantum_register(2)\nRz(q[0], 2 * alpha)", "unbound", "'alpha'"),
    ("Rz(0, later)\nlet later = 1.0", "unbound", "before"),
    ("let x = open('f')", "guard", "open"),
    ("let = 3", "syntax", ""),
])
def test_each_kind_of_problem_is_placed_on_its_line(body, code, word):
    source = "simulate(2) {\n" + body + "\n}\n"
    found = [p for p in check_source(source) if p["code"] == code and word in p["message"]]
    assert found, messages(source)
    line = source.split("\n")[found[0]["line"]]
    assert 0 <= found[0]["start"] < found[0]["end"] <= len(line) and 1 <= found[0]["line"] <= body.count("\n") + 1


def test_places_point_at_the_name_and_not_into_strings():
    p = check_source('print("theta")  # theta\nprint("theta", theta)\n')[0]
    assert (p["line"], p["start"], p["end"]) == (1, 15, 20)


def test_what_cannot_be_known_is_not_reported():
    for source in ("let q = quantum_register(2)\nlet i = int(read_file('n'))\nH(q[i])",
                   "let q = quantum_register(2)\nfor i in range(0) {\n H(q[7])\n}",
                   "let q = quantum_register(2)\nlet k = 0\nfor i in range(3) {\n H(q[k])\n k = 1 - k\n}",
                   "fn f(q, theta) {\n Rx(q, theta)\n}",
                   "let v = [x * 2 for x in range(3)]\nlet g = fn(y) => y + 1\nfor (a, b) in [(1, 2)] {\n print(a + b)\n}"):
        assert check_source(source) == [], (source, messages(source))
    inside = check_source("let q = quantum_register(2)\nif len(q) > 5 {\n H(q[5])\n}\n")
    assert [p["severity"] for p in inside] == ["warning"]


def test_broken_text_is_reported_not_raised():
    assert messages("simulate(2) {\n H(0)\n")[0][:2] == (0, "syntax")
    assert messages("}\n")[0][:2] == (0, "syntax")
    assert messages("fn 3() {\n}\n")[0][1] == "syntax"
    assert messages("let a = = 1")[0][1] == "syntax"
    for text in ("", "\n\n", "é = 1\nprint(é)", "((((", "x = " + "(" * 500 + ")" * 500):
        check_source(text)
    with pytest.raises(ValidationError):
        check_source(None)
    with pytest.raises(ResourceLimitExceeded):
        check_source("#" * 1_000_001)


def test_definitions_of_functions_variables_and_parameters():
    lines = GOOD.split("\n")

    def go(line, name, nth=0):
        column = lines[line].index(name) + 1
        found = find_definition(GOOD, line, column)
        return None if found is None else (found["line"], lines[found["line"]][found["start"]:found["end"]])

    assert go(8, "entangle") == (1, "entangle")
    assert go(11, "angle") == (7, "angle")
    assert go(10, "q[") == (6, "q")
    assert go(10, "i]") == (9, "i")
    assert go(3, "a,") == (1, "a")
    assert go(2, "H(") is None
    assert find_definition(GOOD, 0, 3) is None and find_definition(GOOD, 99, 0) is None
    assert find_definition("simulate(2) {", 0, 1) is None


def test_the_editor_process_answers_and_survives_bad_requests():
    requests = [json.dumps({"id": 1, "method": "check", "source": "H(5)\nprint(é)"}), "not json", json.dumps({"id": 3, "method": "run"}),
                json.dumps({"id": 4, "method": "definition", "source": "let é = 1\nprint(é)", "line": 1, "character": 6})]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(PACKAGE.parent), os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run([sys.executable, "-m", "sansqrit.editor_a44", "serve"], input="\n".join(requests) + "\n", capture_output=True,
                          text=True, encoding="utf-8", timeout=120, env=env)
    answers = [json.loads(x) for x in done.stdout.splitlines()]
    assert done.returncode == 0 and [a["id"] for a in answers] == [1, None, 3, 4]
    assert answers[0]["result"][0]["code"] == "unbound" and "error" in answers[1] and "error" in answers[2]
    assert answers[3]["result"] == {"line": 0, "start": 4, "end": 5}


def test_command_line_and_installation(tmp_path, capsys):
    from sansqrit.editor_a44 import main
    good, bad = tmp_path / "good.sq", tmp_path / "bad.sq"
    good.write_text(GOOD, encoding="utf-8")
    bad.write_text("Rx(0, theta)\n", encoding="utf-8")
    assert main(["check", str(good)]) == 0 and main(["check", str(bad)]) == 1 and main([]) == 2
    assert "bad.sq:1:7: error" in capsys.readouterr().out
    files = install_extension(tmp_path / "ext")
    assert files == ["extension.js", "language-configuration.json", "package.json", "syntaxes/sq.tmLanguage.json"]
    for name in files:
        if name.endswith(".json"):
            json.loads((tmp_path / "ext" / name).read_text(encoding="utf-8"))
    with pytest.raises(ValidationError):
        install_extension(tmp_path / "ext")
    node = shutil.which("node")
    if node:
        assert subprocess.run([node, "--check", str(tmp_path / "ext" / "extension.js")], timeout=60).returncode == 0


def test_the_gate_list_of_the_grammar_is_the_languages():
    from sansqrit.editor_a44 import _GATES, _signatures
    grammar = (PACKAGE / "vscode" / "syntaxes" / "sq.tmLanguage.json").read_text(encoding="utf-8")
    assert "|".join(_GATES) in grammar
    assert _signatures()["CRz"] == (2, 1) and _signatures()["MCX"] == (None, 0) and _signatures()["U3"] == (1, 3)


SUITE = """
const vscode = require("vscode");
const assert = require("assert");
exports.run = async function () {
  const fs = require("fs");
  const report = {};
  const until = async (test) => { for (let i = 0; i < 200; i++) { const v = await test(); if (v) return v; await new Promise((r) => setTimeout(r, 100)); } throw new Error("timed out"); };
  const document = await vscode.workspace.openTextDocument(process.env.SQ_FILE);
  const editor = await vscode.window.showTextDocument(document);
  report.language = document.languageId;
  const found = await until(() => { const d = vscode.languages.getDiagnostics(document.uri); return d.length >= 2 && d; });
  report.diagnostics = found.map((d) => [d.range.start.line, d.range.start.character, d.code, d.message]);
  const locations = await vscode.commands.executeCommand("vscode.executeDefinitionProvider", document.uri, new vscode.Position(6, 6));
  report.definition = [locations[0].range.start.line, locations[0].range.start.character];
  const all = new vscode.Range(0, 0, document.lineCount, 0);
  await editor.edit((e) => e.replace(all, "H(0)\\n"));
  await until(() => vscode.languages.getDiagnostics(document.uri).length === 0);
  report.cleared = true;
  fs.writeFileSync(process.env.SQ_REPORT, JSON.stringify(report));
};
"""

PROGRAM = """fn flip(a) {
    X(a)
}
simulate(2) {
    let q = quantum_register(2)
    H(q[2])
    flip(q[0])
    Rx(q[1], theta)
}
"""


def test_in_a_real_vs_code(tmp_path):
    """Set SANSQRIT_VSCODE to Code.exe (or the code binary) to run; a window opens for a few seconds."""
    code = os.environ.get("SANSQRIT_VSCODE")
    if not code:
        pytest.skip("SANSQRIT_VSCODE is not set")
    install_extension(tmp_path / "ext")
    (tmp_path / "suite.js").write_text(SUITE, encoding="utf-8")
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "a.sq").write_text(PROGRAM, encoding="utf-8")
    (tmp_path / "data" / "User").mkdir(parents=True)
    (tmp_path / "data" / "User" / "settings.json").write_text(json.dumps({"sansqrit.pythonPath": sys.executable, "telemetry.telemetryLevel": "off",
                                                                         "update.mode": "none", "extensions.autoCheckUpdates": False}), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("VSCODE_", "ELECTRON_"))}
    env.update(SQ_FILE=str(tmp_path / "work" / "a.sq"), SQ_REPORT=str(tmp_path / "report.json"),
               PYTHONPATH=os.pathsep.join([str(PACKAGE.parent), os.environ.get("PYTHONPATH", "")]))
    done = subprocess.run([code, f"--user-data-dir={tmp_path / 'data'}", f"--extensions-dir={tmp_path / 'none'}", "--disable-workspace-trust",
                           "--skip-welcome", "--skip-release-notes", *(["--no-sandbox"] if sys.platform == "linux" else []), "--disable-telemetry", f"--extensionDevelopmentPath={tmp_path / 'ext'}",
                           f"--extensionTestsPath={tmp_path / 'suite.js'}", str(tmp_path / "work")], capture_output=True, text=True, timeout=240, env=env)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    print(report)
    assert report["language"] == "sansqrit" and report["cleared"]
    assert [(d[0], d[2]) for d in report["diagnostics"]] == [(5, "wire"), (7, "unbound")]
    assert report["definition"] == [0, 3]
