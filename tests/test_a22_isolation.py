"""Escape tests for .sq programs: the language guard, the names a program can see, and the isolated process."""
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from sansqrit import dsl
from sansqrit.errors import ResourceLimitExceeded, SansqritError, SecurityError, ValidationError
from sansqrit.isolation_a22 import run_isolated

SRC = str(Path(dsl.__file__).resolve().parents[1])

# Every line here ran on the host in 2.0.0a21 or is a close relative of one that did.
ESCAPES = [
    'print(json.codecs.sys.modules["os"].getcwd())',
    'print(json.codecs.builtins.eval("1+1"))',
    'print(json.decoder.scanner.re.enum.sys.version)',
    'print(Path("pyproject.toml").read_text())',
    'g = (x for x in [1])\nprint(g.gi_frame.f_builtins)',
    'g = (x for x in [1])\nprint("{0.gi_frame.f_lineno}".format(g))',
    'print("{0.__globals__}".format(H))',
    'print("{a.__class__}".format_map({"a": 1}))',
    'print(str.format("{0.__class__}", 1))',
    'print(().__class__)',
    'print(__import__("os").getcwd())',
    'import os',
    'print(open("x"))',
    'print(eval("1"))',
    'print(getattr(1, "real"))',
    'print(type(1).__subclasses__())',
]


@pytest.mark.parametrize("source", ESCAPES)
def test_known_escapes_are_refused_in_process(source):
    with pytest.raises((SansqritError, NameError, AttributeError)):
        dsl.run_code(source)


def test_class_patterns_cannot_read_internal_names():
    for name in ("__class__", "gi_frame"):
        with pytest.raises(SecurityError):
            dsl.guard_translated(f"match 1:\n    case object({name}=c):\n        print(c)\n")


def test_no_host_module_is_reachable_from_program_names():
    """Follow every attribute the guard allows, from all program names and from live engine objects."""
    env = dsl.make_globals()
    seeds = [(k, v) for k, v in env.items()]
    for backend in ("sparse", "mps", "stabilizer", "density"):
        ns = dsl.run_code(f'simulate(2, engine="{backend}", seed=1) {{\n    H(0)\n    r = measure_all(shots=4)\n    e = current_engine()\n}}')
        seeds += [(f"{backend}:{k}", v) for k, v in ns.items() if k in {"r", "e"}]
    assert len(seeds) > 200
    seen, queue, found = set(), [(n, v, 0) for n, v in seeds], []
    for path, value, depth in queue:
        if isinstance(value, types.ModuleType):
            found.append(path)
            continue
        if id(value) in seen or depth > 5 or isinstance(value, (int, float, str, bytes, complex, type(None))):
            continue
        seen.add(id(value))
        if isinstance(value, dict):
            queue += [(f"{path}[{k!r}]", v, depth + 1) for k, v in list(value.items())[:200]]
        elif isinstance(value, (list, tuple, set, frozenset)):
            queue += [(f"{path}[]", v, depth + 1) for v in list(value)[:50]]
        for name in dir(value):
            if name.startswith("_") or name in dsl._BLOCKED_ATTRIBUTES:
                continue
            try:
                queue.append((f"{path}.{name}", getattr(value, name), depth + 1))
            except Exception:
                pass
    assert len(seen) > 500 and not found, found[:10]
    assert "Path" not in env and not any(isinstance(v, Path) or v is Path for v in env.values())


def test_useful_json_and_csv_still_work():
    r = dsl.run_code('d = json.loads("[1, 2]")\nt = json.dumps(d)\nrows = csv.reader(["a,b", "1,2"])')
    assert r["d"] == [1, 2] and r["t"] == "[1, 2]" and r["rows"] == [["a", "b"], ["1", "2"]]


# ------------------------------------------------------------------ isolated process
def test_isolated_program_returns_output_and_values():
    source = 'n = 3\nsimulate(3, seed=5) {\n    H(0)\n    CNOT(0, 1)\n    CNOT(1, 2)\n    counts = measure_all(shots=200)\n}\nprint("done", n)'
    r = run_isolated(source)
    assert r["output"] == "done 3\n" and r["values"]["n"] == 3
    assert set(r["values"]["counts"]) == {"000", "111"} and sum(r["values"]["counts"].values()) == 200
    assert r["limits"] and r["values"]["counts"] == dsl.run_code(source)["counts"]


def test_isolated_program_errors_keep_their_kind():
    with pytest.raises(SecurityError):
        run_isolated(ESCAPES[0])
    with pytest.raises(SecurityError):
        run_isolated('print(read_file("notes.txt"))')
    with pytest.raises(SecurityError):
        run_isolated('write_file("notes.txt", "x")')
    with pytest.raises(ValidationError, match="ZeroDivisionError"):
        run_isolated("print(1 / 0)")
    with pytest.raises(ValidationError):
        run_isolated("x = 1", seconds=0)


def test_time_limit_covers_the_program_and_not_the_start():
    import time
    start = time.perf_counter()
    run_isolated("x = 1")
    startup = time.perf_counter() - start
    # Half of the measured start would never be enough if the start were counted, however busy the computer is.
    assert run_isolated("x = 1", seconds=max(0.1, startup / 2))["values"] == {"x": 1}
    start = time.perf_counter()
    with pytest.raises(ResourceLimitExceeded, match="time limit"):
        run_isolated("while true {\n    x = 1\n}", seconds=2)
    assert time.perf_counter() - start < 3 * startup + 6


def test_command_line_isolation(tmp_path, capsys):
    from sansqrit.cli import main
    good, bad = tmp_path / "good.sq", tmp_path / "bad.sq"
    good.write_text('print("hello from isolation")', encoding="utf-8")
    bad.write_text('print(read_file("good.sq"))', encoding="utf-8")
    assert main(["run", str(good), "--isolated"]) == 0 and "hello from isolation" in capsys.readouterr().out
    assert main(["run", str(bad), "--isolated"]) == 1 and "SecurityError" in capsys.readouterr().err


@pytest.mark.parametrize("source,limits", [
    ("while true {\n    x = 1\n}", {"seconds": 1}),
    ('while true {\n    print("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")\n}', {"output_chars": 5000}),
    ("x = [0] * 200000000\ny = [1] * 200000000", {"memory_bytes": 600 << 20}),
    ('text = "a" * 3000000', {"output_chars": 1000}),
    ("fn f(n) {\n    return f(n + 1)\n}\nf(0)", {})])
def test_quotas_stop_a_program(source, limits):
    with pytest.raises(ResourceLimitExceeded):
        run_isolated(source, **limits)


HOOK = """
import sys
sys.path.insert(0, sys.argv[1])
import json, os, socket, subprocess, ctypes, sqlite3, shutil, tempfile
from sansqrit.isolation_a22 import _install_hook
secret = sys.argv[2]
names = sorted(k for k in os.environ if "SECRET" in k)
_install_hook([sys.base_prefix, sys.prefix])
def attempt(f):
    try:
        f()
    except Exception as e:
        return type(e).__name__
    return "ran"
tries = {
    "read": lambda: open(secret).read(),
    "read_bytes_path": lambda: open(os.fsencode(secret)).read(),
    "low_level_read": lambda: os.open(secret, os.O_RDONLY),
    "relative": lambda: open(os.path.join(sys.base_prefix, "..", os.path.relpath(secret, os.path.dirname(sys.base_prefix)))).read()
        if os.path.splitdrive(secret)[0].lower() == os.path.splitdrive(sys.base_prefix)[0].lower() else open(secret).read(),
    "write_inside_python": lambda: open(os.path.join(sys.base_prefix, "planted.txt"), "w"),
    "append": lambda: open(secret, "a"),
    "list": lambda: os.listdir(os.path.dirname(secret)),
    "scan": lambda: list(os.scandir(os.path.dirname(secret))),
    "delete": lambda: os.remove(secret),
    "rename": lambda: os.rename(secret, secret + "x"),
    "socket": lambda: socket.create_connection(("127.0.0.1", 9)),
    "resolve": lambda: socket.getaddrinfo("localhost", 80),
    "process": lambda: subprocess.run([sys.executable, "-c", "1"]),
    "shell": lambda: os.system("echo x"),
    "native": lambda: ctypes.CDLL("kernel32" if os.name == "nt" else None),
    "sqlite": lambda: sqlite3.connect(secret),
    "copy": lambda: shutil.copyfile(secret, secret + "2"),
    "temp": lambda: tempfile.mkdtemp(),
}
print(json.dumps({"names": names, **{k: attempt(f) for k, f in tries.items()}}))
"""


def test_audit_hook_alone_stops_plain_python(tmp_path):
    """The second layer, attacked directly with ordinary Python that the language guard would never let through."""
    import json
    secret = tmp_path / "secret.txt"
    secret.write_text("token", encoding="utf-8")
    r = subprocess.run([sys.executable, "-I", "-B", "-c", HOOK, SRC, str(secret)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    out.pop("names")
    assert out.pop("temp") in {"SecurityError", "FileNotFoundError"}  # no folder is writable, which Python may notice first
    assert set(out.values()) == {"SecurityError"}, out
    assert secret.read_text(encoding="utf-8") == "token" and [p.name for p in tmp_path.iterdir()] == ["secret.txt"]
    assert not (Path(sys.base_prefix) / "planted.txt").exists()


def test_isolated_process_gets_no_caller_secrets(monkeypatch, tmp_path):
    """The child's environment is captured by replacing the interpreter command, not by asking the program."""
    from sansqrit import isolation_a22
    monkeypatch.setenv("MY_SECRET_TOKEN", "do-not-leak")
    seen = {}
    real = subprocess.Popen

    def spy(command, **options):
        seen.update(options["env"])
        return real(command, **options)
    monkeypatch.setattr(isolation_a22.subprocess, "Popen", spy)
    assert run_isolated("x = 1")["values"] == {"x": 1}
    assert "MY_SECRET_TOKEN" not in seen and not any("do-not-leak" in v for v in seen.values())
    assert set(seen) <= {"SANSQRIT_SANDBOX", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "SYSTEMROOT"}
