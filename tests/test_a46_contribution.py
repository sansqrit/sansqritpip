"""V2-186 and the architecture rows G-17, G-18, G-21, G-40."""
import importlib
import json
import os
import pathlib
import re
import subprocess
import sys
import zipfile

ROOT = pathlib.Path(os.environ.get("SANSQRIT_SOURCE_TREE") or pathlib.Path(__file__).resolve().parents[1])


def _install(folder, broken=False):
    """The sample plugin as a wheel made by hand from its own files, installed into an empty folder."""
    source, info = ROOT / "examples/external_plugin", "acme_sum-1.0.dist-info"
    files = {p.relative_to(source).as_posix(): p.read_text(encoding="utf-8") for p in (source / "acme_sum").iterdir() if p.is_file()}
    if broken:
        files["acme_sum/__init__.py"] = files["acme_sum/__init__.py"].replace('sum(inputs["values"])', 'sum(inputs["values"]) + 1')
    files |= {f"{info}/METADATA": "Metadata-Version: 2.1\nName: acme-sum\nVersion: 1.0\nLicense: MIT\n",
              f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
              f"{info}/entry_points.txt": "[sansqrit.plugins]\nacme_sum = acme_sum:plugin\n"}
    wheel = folder / "acme_sum-1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
        z.writestr(f"{info}/RECORD", "".join(f"{n},,\n" for n in [*files, f"{info}/RECORD"]))
    target = folder / "site"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--no-compile", "--target", str(target), str(wheel)],
                   check=True, capture_output=True, timeout=300)
    return target


def _check(target):
    import sansqrit

    path = os.pathsep.join([str(pathlib.Path(sansqrit.__file__).resolve().parents[1]), str(target)])
    return subprocess.run([sys.executable, str(ROOT / "tools/check_contribution.py"), "acme.sum"], capture_output=True, text=True, timeout=300,
                          env={**os.environ, "PYTHONPATH": path, "PYTHONDONTWRITEBYTECODE": "1"})


def test_the_sample_plugin_passes_the_documented_checks(tmp_path):
    assert "python tools/check_contribution.py acme.sum" in (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert json.loads((ROOT / "examples/external_plugin/acme_sum/sansqrit_plugin.json").read_text())["contracts"]
    done = _check(_install(tmp_path))
    assert done.returncode == 0 and done.stdout.strip() == "passes", done.stdout + done.stderr


def test_a_plugin_that_breaks_its_contract_fails_them(tmp_path):
    done = _check(_install(tmp_path, broken=True))
    assert done.returncode == 1 and "acme.sum" in done.stdout, done.stdout + done.stderr


def test_the_architecture_page_names_only_modules_that_exist():
    text = (ROOT / "docs/ARCHITECTURE.md").read_text(encoding="utf-8")
    names = set(re.findall(r"`sansqrit\.([a-z_0-9]+)", text))
    assert len(names) >= 10
    for name in names:
        importlib.import_module("sansqrit." + name)
    for said in ("not a layer of their own", "inside the simulators", "not written in Rust or WebAssembly", "Local mode"):
        assert said.lower() in text.lower()
    for name in ("RUNBOOK.md", "PILOT_PLAYBOOK.md"):
        assert (ROOT / "docs" / name).read_text(encoding="utf-8").startswith("# ")
