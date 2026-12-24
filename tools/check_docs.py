"""Run every snippet, command and link in the documentation.

    python tools/check_docs.py                     all documents and packaged examples
    python tools/check_docs.py docs/API_REFERENCE.md   chosen documents
    python tools/check_docs.py --online            also request every web link
    python tools/check_docs.py --examples none     leave out snippets that are copies of packaged example files

What happens to each fenced block:

* ``python``     run in order in one namespace per document, in a new process and an empty folder
* ``sansqrit``   run on its own
* ``bash``/``sh``  every ``sansqrit`` and ``python -m sansqrit...`` command is run; ``pip install`` extras, tools, modules and test patterns must exist;
                 the few remaining shell words are on a list, anything else fails
* ``json``       parsed; ``mermaid`` must name a known diagram type; ``text`` is not code

A block that fails only because an optional package is missing is reported as "not run", never as passed. The exit code is 1
if anything failed. ``--require qiskit`` (and so on) turns "not run" for that package into a failure.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatch
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
FENCE = re.compile(r"^```([^\n]*)\n(.*?)^```[ \t]*$", re.S | re.M)
OPTIONAL = {"qiskit": r"No module named 'qiskit'|Qiskit is not installed|install sansqrit\[qiskit\] with QPY support", "qiskit_aer": r"No module named 'qiskit_aer'|Qiskit Aer is not installed",
            "cirq": r"No module named 'cirq'|Cirq is not installed", "braket": r"No module named 'braket'|Braket(?: SDK)? is not installed",
            "pennylane": r"No module named 'pennylane'|PennyLane is not installed", "cupy": r"requires CuPy|No module named 'cupy'",
            "openpyxl": r"No module named 'openpyxl'|sansqrit\[data\]", "pyarrow": r"No module named 'pyarrow'|need pyarrow", "stim": r"No module named 'stim'|Stim is not installed", "pymatching": r"No module named 'pymatching'",
            **{name: rf"sansqrit\[{name}\]" for name in ("qir", "pytket", "pyzx", "qcec", "qsharp", "openpulse", "mlir")}}
SHELL_WORDS = {"cd", "git", "source", "rm"}
DIAGRAMS = ("flowchart", "graph", "sequenceDiagram", "stateDiagram", "classDiagram")
WORKER_PORTS = (8765, 8766)


def documents() -> list[Path]:
    docs = sorted((ROOT / "docs").glob("*.md"))
    packaged = [p for p in sorted((ROOT / "src/sansqrit/docs").glob("*.md")) if not (ROOT / "docs" / p.name).exists()]
    return [ROOT / "README.md", *docs, *packaged, ROOT / "src/sansqrit/data/training/README.md"]


def snippets(path: Path) -> list[tuple[int, str, str]]:
    text = path.read_text(encoding="utf-8")
    return [(text[:m.start()].count("\n") + 2, m.group(1).strip().lower(), m.group(2)) for m in FENCE.finditer(text)]


def normal(source: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", source).strip().encode()).hexdigest()


def examples() -> dict[str, Path]:
    return {normal(p.read_text(encoding="utf-8")): p for p in sorted((ROOT / "src/sansqrit/examples").rglob("*.sq"))}


# ------------------------------------------------------------------- static checks
def anchors(text: str) -> set[str]:
    out: dict[str, int] = {}
    names = set()
    for m in re.finditer(r"^#{1,6}\s+(.+?)\s*#*$", FENCE.sub("", text), re.M):
        name = re.sub(r"[^\w\- ]", "", re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", m.group(1)).replace("`", "").lower()).replace(" ", "-")
        names.add(name if name not in out else f"{name}-{out[name]}")
        out[name] = out.get(name, 0) + 1
    return names


def nowhere(url: str) -> bool:
    """Names reserved for examples and tests (RFC 2606) and the reader's own computer: no page can be there."""
    host = (urlsplit(url).hostname or "").lower()
    return host == "localhost" or host.startswith("127.") or bool(re.search(r"(^|\.)(example|example\.(com|net|org)|test|invalid|localhost)$", host))


def links(path: Path) -> tuple[list[str], set[str]]:
    """Problems with local links, and the web addresses found."""
    text = path.read_text(encoding="utf-8")
    prose, problems, web = FENCE.sub("", text), [], set(re.findall(r"https?://[^\s)>\]`\"']+", FENCE.sub("", text)))
    for target in re.findall(r"\]\(<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\)", prose):
        if re.match(r"[a-z][a-z0-9+.-]*:", target):
            continue
        file, _, anchor = target.partition("#")
        there = (path.parent / file).resolve() if file else path
        if not there.exists():
            problems.append(f"{path.relative_to(ROOT)}: link to missing file {target}")
        elif anchor and there.suffix == ".md" and anchor not in anchors(there.read_text(encoding="utf-8")):
            problems.append(f"{path.relative_to(ROOT)}: link to missing heading {target}")
    return problems, web


def request(url: str) -> str | None:
    import urllib.error
    import urllib.request
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "docs-link-check"}), timeout=30) as r:
                return None if r.status < 400 else f"{url}: HTTP {r.status}"
        except urllib.error.HTTPError as exc:
            problem = f"{url}: HTTP {exc.code}"
        except OSError as exc:
            problem = f"{url}: {exc}"
        time.sleep(2 * (attempt + 1))
    return problem


def versions() -> list[str]:
    """The package version must be the one the documentation, project file and changelog name."""
    import sansqrit
    v, problems = sansqrit.__version__, []
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    if f'version = "{v}"' not in project:
        problems.append(f"pyproject.toml does not name version {v}")
    if not re.search(rf"^## {re.escape(v)}$", (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), re.M):
        problems.append(f"CHANGELOG.md has no section for {v}")
    for name in ("README.md", "docs/API_REFERENCE.md", "docs/API_INDEX.md"):
        if v not in (ROOT / name).read_text(encoding="utf-8")[:1500]:
            problems.append(f"{name} does not name version {v} at its start")
    for p in sorted((ROOT / "src/sansqrit/docs").glob("*.md")):
        source = ROOT / "docs" / p.name
        if source.exists() and source.read_bytes().replace(b"\r\n", b"\n") != p.read_bytes().replace(b"\r\n", b"\n"):
            problems.append(f"packaged copy of docs/{p.name} is out of date")
    return problems


# -------------------------------------------------------------- one document, in its own process
def command(line: str, work: Path) -> str | None:
    """Check one shell line. Returns a problem or None."""
    words = shlex.split(line, comments=True)
    if not words:
        return None
    if words[0] in SHELL_WORDS:
        return None
    if words[0] == "sansqrit":
        from sansqrit.cli import build_parser, main
        try:
            args = build_parser().parse_args(words[1:])
        except SystemExit:
            return "arguments are not accepted"
        if words[1] == "worker":  # runs until stopped; check that these arguments may start one
            from sansqrit.security import is_loopback
            return None if is_loopback(args.host) or args.token or args.allow_insecure else "the worker refuses this address without --token"
        code = main(words[1:])
        return f"exit code {code}" if code else None
    if words[0] in {"python", "python3"} and words[1:2] == ["-m"]:
        words = words[2:]
    elif words[0] in {"python", "python3"} and words[1:2] == ["-c"]:
        exec(compile(words[2], line, "exec"), {})
        return None
    elif words[0] in {"python", "python3"} and len(words) > 1 and words[1].endswith(".py"):
        return None if (ROOT / words[1]).is_file() else f"no file {words[1]}"
    if words[0] == "pip" and words[1:2] == ["install"]:
        project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        for w in words[2:]:
            for extra in ",".join(re.findall(r"^(?:sansqrit|\.)\[([^\]]+)\]", w)).split(","):
                if extra and not re.search(rf"^{re.escape(extra)} = \[", project, re.M):
                    return f"no extra {extra!r}"
        return None
    if words[0] == "unittest" and "-p" in words:
        pattern = words[words.index("-p") + 1]
        return None if any(fnmatch(p.name, pattern) for p in (ROOT / "tests").glob("*.py")) else f"no test file matches {pattern}"
    if words[0] == "pytest":
        return next((f"no file {w}" for w in words[1:] if w.startswith("tests/") and not (ROOT / w).exists()), None)
    if words[0] in {"build", "twine", "venv"}:
        return None
    if words[0].startswith("sansqrit."):
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", *words], cwd=work, capture_output=True, text=True, timeout=300, env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
        return f"exit code {r.returncode}: {r.stderr[-300:]}" if r.returncode else None
    return f"unknown command {words[0]!r}"


def shell(source: str, work: Path) -> str | None:
    here = re.compile(r"^python3? - <<'?(\w+)'?\n(.*?)^\1$", re.S | re.M)
    for m in here.finditer(source):
        exec(compile(m.group(2), "here-document", "exec"), {"__name__": "__main__"})
    for line in here.sub("", source).replace("\\\n", " ").splitlines():
        problem = command(line, work)
        if problem:
            return f"{line.strip()}: {problem}"
    return None


def prepare(work: Path) -> None:
    """Files that the guides assume the reader has."""
    import shutil
    shutil.copytree(ROOT / "src/sansqrit/examples", work / "examples", ignore=lambda d, names: [n for n in names if n[:3] not in {"001", "278", "283", "300"} and "." in n])
    for name in ("bell.sq", "program.sq"):
        shutil.copy(next((ROOT / "src/sansqrit/examples").glob("001*.sq")), work / name)
    try:
        import openpyxl
    except ImportError:
        return
    book = openpyxl.Workbook()
    orders = book.active
    orders.title = "orders"
    for row in (["id", "x", "y", "demand"], ["a", 1, 0, 1], ["b", 0, 1, 1], ["c", 1, 1, 1]):
        orders.append(row)
    fleet = book.create_sheet("fleet")
    for row in (["id", "capacity"], ["van1", 2], ["van2", 2]):
        fleet.append(row)
    book.save(work / "orders.xlsx")


def child(path: Path, chosen: list[int]) -> None:
    import warnings
    warnings.simplefilter("ignore")
    from sansqrit import dsl
    work = Path.cwd()
    prepare(work)
    # The documented code runs as a script would: worker processes import this file again, so it must exist and be harmless.
    module = type(sys)("__main__")
    module.__file__ = None
    checker, sys.modules["__main__"] = sys.modules["__main__"], module
    for number, language, source in snippets(path):
        if chosen and number not in chosen:
            continue
        start, problem = time.perf_counter(), None
        output = io.StringIO()
        try:
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                if language == "python":
                    exec(compile(source, f"{path.name}:{number}", "exec"), module.__dict__)
                elif language == "sansqrit":
                    dsl.run_code(source, filename=f"{path.name}:{number}")
                elif language in {"bash", "sh", "shell"}:
                    problem = shell(source, work)
                    if problem:
                        problem += " | " + output.getvalue()[-300:]
                elif language == "json":
                    json.loads(source)
                elif language == "mermaid":
                    problem = None if source.strip().startswith(DIAGRAMS) else "unknown diagram type"
                elif language not in {"text", ""}:
                    problem = f"unknown snippet language {language!r}"
        except BaseException as exc:
            problem = f"{type(exc).__name__}: {exc}"
        missing = next((k for k, pattern in OPTIONAL.items() if problem and re.search(pattern, problem)), None)
        print("@row " + json.dumps({"file": path.name, "line": number, "language": language or "text", "seconds": round(time.perf_counter() - start, 2),
                                   "problem": problem, "missing": missing}), flush=True)
    sys.modules["__main__"] = checker


def run(path: Path, chosen=(), timeout: float = 900) -> list[dict]:
    """Check the snippets of one document in a new process, inside a temporary folder."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
        env = {**os.environ, "SANSQRIT_HOME": str(Path(work) / "home"), "SANSQRIT_WORKSPACE": work, "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}
        command = [sys.executable, str(Path(__file__).resolve()), "--child", str(path), *map(str, chosen)]
        try:
            r = subprocess.run(command, cwd=work, env=env, capture_output=True, text=True, encoding="utf-8", timeout=timeout)
        except subprocess.TimeoutExpired:
            return [{"file": path.name, "line": 0, "language": "", "seconds": timeout, "problem": "time limit exceeded", "missing": None}]
    rows = [json.loads(line[5:]) for line in r.stdout.splitlines() if line.startswith("@row ")]
    expected = len(chosen) or len(snippets(path))
    if r.returncode or len(rows) != expected:
        rows.append({"file": path.name, "line": 0, "language": "", "seconds": 0, "problem": f"the checker process ended early: {r.stderr[-500:]}", "missing": None})
    return rows


def example_chunk(paths: list[Path]) -> list[dict]:
    code = ("import sys, json, io, contextlib\nfrom sansqrit import dsl\nfor p in sys.stdin.read().splitlines():\n    problem = None\n    try:\n"
            "        with contextlib.redirect_stdout(io.StringIO()):\n            dsl.run_file(p)\n    except BaseException as e:\n        problem = f'{type(e).__name__}: {e}'\n"
            "    print(json.dumps([p, problem]), flush=True)\n")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
        env = {**os.environ, "SANSQRIT_HOME": str(Path(work) / "home"), "SANSQRIT_WORKSPACE": work, "PYTHONIOENCODING": "utf-8"}
        r = subprocess.run([sys.executable, "-W", "ignore", "-c", code], input="\n".join(map(str, paths)), cwd=work, env=env, capture_output=True, text=True, encoding="utf-8", timeout=1800)
    rows = [json.loads(line) for line in r.stdout.splitlines()]
    out = [{"file": Path(p).name, "line": 1, "language": "sansqrit", "seconds": 0, "problem": problem,
            "missing": next((k for k, pattern in OPTIONAL.items() if problem and re.search(pattern, problem)), None)} for p, problem in rows]
    if len(rows) != len(paths):
        out.append({"file": "examples", "line": 0, "language": "", "seconds": 0, "problem": f"the example runner ended early: {r.stderr[-500:]}", "missing": None})
    return out


@contextlib.contextmanager
def workers():
    """Two local shard workers for the distributed examples."""
    started = []
    try:
        for port in WORKER_PORTS:
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    continue  # one is already there
            started.append(subprocess.Popen([sys.executable, "-m", "sansqrit.cli", "worker", "--port", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        deadline = time.time() + 60
        for port in WORKER_PORTS:
            while time.time() < deadline:
                with socket.socket() as s:
                    if s.connect_ex(("127.0.0.1", port)) == 0:
                        break
                time.sleep(0.2)
        yield
    finally:
        for p in started:
            p.kill()
            p.wait()


def check(paths=None, *, with_examples: bool = True, online: bool = False, jobs: int = 2) -> dict:
    """Check documents; returns {"rows": [...], "problems": [...], "web": [...], "copies": n}."""
    everything = paths is None
    paths = documents() if everything else [Path(p).resolve() for p in paths]
    known, problems, web, work, used = examples(), versions() if everything else [], set(), [], set()
    copies = 0
    for p in paths:
        found, urls = links(p)
        problems += found
        web |= urls
        own = []
        for number, language, source in snippets(p):
            example = known.get(normal(source)) if language == "sansqrit" else None
            if example:
                copies += 1
                used.add(example)
            else:
                own.append(number)
        if own:
            work.append((p, own))
    if everything:
        used = set(known.values())
    todo = sorted(used) if with_examples else []
    chunks = [todo[k::8] for k in range(8) if todo[k::8]]
    with workers(), ThreadPoolExecutor(jobs) as pool:
        parts = [pool.submit(run, p, own) for p, own in work] + [pool.submit(example_chunk, c) for c in chunks]
        rows = [r for f in parts for r in f.result()]
    if online:
        with ThreadPoolExecutor(4) as pool:
            problems += [x for x in pool.map(request, sorted(u for u in web if not nowhere(u))) if x]
    return {"rows": rows, "problems": problems, "web": sorted(web), "copies": copies}


def main() -> int:
    if sys.argv[1:2] == ["--child"]:
        child(Path(sys.argv[2]), [int(x) for x in sys.argv[3:]])
        return 0
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("documents", nargs="*")
    ap.add_argument("--online", action="store_true")
    ap.add_argument("--examples", choices=["all", "none"], default="all")
    ap.add_argument("--require", action="append", default=[], choices=sorted(OPTIONAL))
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--json")
    a = ap.parse_args()
    report = check(a.documents or None, with_examples=a.examples == "all", online=a.online, jobs=a.jobs)
    failed = [r for r in report["rows"] if r["problem"] and (not r["missing"] or r["missing"] in a.require)]
    absent = [r for r in report["rows"] if r["problem"] and r not in failed]
    for r in failed:
        print(f"FAILED {r['file']}:{r['line']} [{r['language']}] {r['problem'][:400]}")
    for x in report["problems"]:
        print("PROBLEM", x)
    for r in absent:
        print(f"not run {r['file']}:{r['line']} needs {r['missing']}")
    if os.environ.get("GITHUB_ACTIONS"):  # annotations can be read without access to the job log
        for text in [f"{r['file']}:{r['line']} {r['problem']}" for r in failed][:5] + report["problems"][:4]:
            print("::error title=documentation::" + text[-1500:].replace("%", "%25").replace("\r", "").replace("\n", "%0A"))
    good = len(report["rows"]) - len(failed) - len(absent)
    print(f"{good} snippets and examples passed, {len(failed)} failed, {len(absent)} not run; {report['copies']} further snippets are copies of examples; "
          f"{len(report['web'])} web links {'requested' if a.online else 'listed, not requested'}; {len(report['problems'])} other problems")
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 1 if failed or report["problems"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
