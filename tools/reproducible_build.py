"""Build the distributions so that others can build the same ones, and check a build against the recorded hashes.

    pip install -r release/build-requirements.txt
    python tools/reproducible_build.py record              # writes release/manifest.json
    python tools/reproducible_build.py verify --out dist   # builds twice and compares with release/manifest.json

``verify`` builds in two folders with different names. The two wheels must be the same to the last byte, and so must the two source
archives. Every file inside must have the recorded hash. The hash of the archives themselves is compared only on the Python and system
that recorded it, because compression libraries differ. Known reasons for differences are listed in docs/V2_A30_ARCHITECTURE.md.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST, PINS = ROOT / "release/manifest.json", ROOT / "release/build-requirements.txt"
SOURCES = ("src", "docs", "examples", "tests", "tools", "native", ".github", "pyproject.toml", "setup.py", "MANIFEST.in", "README.md", "LICENSE", "CHANGELOG.md", "CONTRIBUTING.md")
# scripts/ holds tools of version 0.3 and is not packed
EPOCH = 1735689600  # 2025-01-01, the time stamp of every packed file
_SKIP = {"__pycache__", ".pytest_cache", ".hypothesis"}
digest = lambda data: hashlib.sha256(data).hexdigest()


def source_files(root: Path) -> list[Path]:
    out = []
    for name in SOURCES:
        p = root / name
        found = [p] if p.is_file() else [x for x in p.rglob("*") if x.is_file()] if p.is_dir() else []
        out += [x for x in found if not _SKIP & set(x.parts) and x.suffix not in {".pyc", ".pyd", ".so"} and not any(part.endswith(".egg-info") for part in x.parts)]
    return sorted(out, key=lambda x: x.relative_to(root).as_posix())


def source_hash(root: Path) -> str:
    """One hash for all files that go into a build. It does not depend on time stamps or line-ending settings."""
    h = hashlib.sha256()
    for x in source_files(root):
        h.update(f"{x.relative_to(root).as_posix()}\0{digest(_plain(x))}\n".encode())
    return h.hexdigest()


def _plain(path: Path) -> bytes:
    data = path.read_bytes()
    return data if b"\0" in data[:8192] or path.suffix in {".gz", ".xlsx", ".png"} else data.replace(b"\r\n", b"\n")


def pinned() -> dict[str, str]:
    return dict(re.fullmatch(r"([A-Za-z0-9_-]+)==([^\s;]+)", x.strip()).groups() for x in PINS.read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#"))


def check_tools() -> None:
    wrong = {k: version(k) for k, v in pinned().items() if version(k) != v}
    if wrong:
        raise SystemExit(f"these build tools have other versions than release/build-requirements.txt: {wrong}")


def build(root: Path, out: Path) -> list[Path]:
    """Copy the sources to a new folder with equal times and permissions, build there, and pack the archives in a fixed order."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        tree = Path(folder) / f"tree-{os.path.basename(out)}"
        for x in source_files(root):
            to = tree / x.relative_to(root)
            to.parent.mkdir(parents=True, exist_ok=True)
            to.write_bytes(_plain(x))
            os.utime(to, (EPOCH, EPOCH))
        env = {**os.environ, "SOURCE_DATE_EPOCH": str(EPOCH), "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1"}
        env.pop("PYTHONPATH", None)
        raw = Path(folder) / "raw"
        r = subprocess.run([sys.executable, "-m", "build", "--no-isolation", "--outdir", str(raw), str(tree)], env=env, capture_output=True, text=True, errors="replace")
        if r.returncode:
            raise SystemExit("the build failed:\n" + (r.stdout + r.stderr)[-3000:])
        out.mkdir(parents=True, exist_ok=True)
        made = []
        for x in sorted(raw.iterdir()):
            (pack_wheel if x.suffix == ".whl" else pack_sdist)(x, out / x.name)
            made.append(out / x.name)
        return made


def _lines(name: str, data: bytes) -> bytes:
    """setuptools writes these files with the line ends of the computer it runs on."""
    return data.replace(b"\r\n", b"\n") if name.rsplit("/", 1)[-1] in {"METADATA", "PKG-INFO", "setup.cfg"} or ".egg-info/" in name else data


def pack_wheel(source: Path, to: Path) -> None:
    with zipfile.ZipFile(source) as z, zipfile.ZipFile(to, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as new:
        names = [n for n in z.namelist() if not n.endswith("/")]
        last = lambda n: ".dist-info/" in n  # wheels keep their records at the end
        record = []
        for n in sorted(names, key=lambda n: (last(n), n.endswith("/RECORD"), n)):
            if n.endswith("/RECORD"):
                body = "".join(f"{x}\n" for x in [*record, f"{n},,"]).encode()
            else:
                body = _lines(n, z.read(n))
                record.append(f"{n},sha256={base64.urlsafe_b64encode(hashlib.sha256(body).digest()).rstrip(b'=').decode()},{len(body)}")
            info = zipfile.ZipInfo(n, (2025, 1, 1, 0, 0, 0))
            info.compress_type, info.create_system, info.external_attr = zipfile.ZIP_DEFLATED, 3, 0o100644 << 16
            new.writestr(info, body)


def pack_sdist(source: Path, to: Path) -> None:
    data = io.BytesIO()
    with tarfile.open(source) as t, tarfile.open(fileobj=data, mode="w", format=tarfile.PAX_FORMAT) as new:
        for m in sorted((m for m in t.getmembers() if m.isfile()), key=lambda m: m.name):
            info = tarfile.TarInfo(m.name)
            body = _lines(m.name, t.extractfile(m).read())
            info.size, info.mtime, info.mode = len(body), EPOCH, 0o644
            new.addfile(info, io.BytesIO(body))
    with to.open("wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, compresslevel=9, mtime=EPOCH) as z:
        z.write(data.getvalue())


def contents(path: Path) -> dict[str, str]:
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as z:
            return {n: digest(z.read(n)) for n in sorted(z.namelist())}
    with tarfile.open(path) as t:
        return {m.name: digest(t.extractfile(m).read()) for m in sorted(t.getmembers(), key=lambda m: m.name) if m.isfile()}


def place() -> str:
    return f"{platform.system()} {platform.machine()}, Python {platform.python_version()}"


def compare(archives: list[Path], manifest: dict) -> tuple[list[str], list[str]]:
    """Problems, and remarks that are not problems."""
    problems, remarks = [], []
    found = {x.name: x for x in archives}
    if set(found) != set(manifest["archives"]):
        return [f"built {sorted(found)}, recorded {sorted(manifest['archives'])}"], []
    for name, want in manifest["archives"].items():
        have = contents(found[name])
        for f in sorted({*have, *want["files"]}):
            if have.get(f) != want["files"].get(f):
                problems.append(f"{name}: {f} " + ("is missing" if f not in have else "is not recorded" if f not in want["files"] else "has other content"))
        if digest(found[name].read_bytes()) != want["sha256"]:
            (problems if manifest["place"] == place() else remarks).append(f"{name}: the archive has another hash than on {manifest['place']}")
    return problems, remarks


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["record", "verify"])
    p.add_argument("--out", type=Path, help="keep the built archives here")
    p.add_argument("--allow-changed-source", action="store_true", help="only build twice if the sources differ from the recorded ones")
    a = p.parse_args(argv)
    check_tools()
    now = source_hash(ROOT)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        one, two = build(ROOT, Path(folder) / "one"), build(ROOT, Path(folder) / "another-name")
        differ = [x.name for x, y in zip(one, two) if x.name != y.name or x.read_bytes() != y.read_bytes()]
        if differ or len(one) != 2 or len(two) != 2:
            print(f"two builds of the same sources differ: {differ}", file=sys.stderr)
            return 1
        print("two builds in different folders are the same to the last byte")
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
            for x in one:
                shutil.copyfile(x, a.out / x.name)
        if a.action == "record":
            MANIFEST.write_text(json.dumps({"schema": "sansqrit.release-manifest/1", "source_sha256": now, "place": place(), "source_date_epoch": EPOCH, "tools": pinned(),
                                            "archives": {x.name: {"sha256": digest(x.read_bytes()), "files": contents(x)} for x in one}}, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
            print(f"recorded {', '.join(x.name for x in one)}")
            return 0
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if now != manifest["source_sha256"]:
            print("the sources differ from the recorded ones; run `python tools/reproducible_build.py record` before a release", file=sys.stderr)
            if os.environ.get("GITHUB_ACTIONS") and not a.allow_changed_source:
                print("::error::the sources differ from the recorded ones")
            return 0 if a.allow_changed_source else 1
        problems, remarks = compare(one, manifest)
    for x in remarks:
        print("note:", x)
    for x in problems[:50]:
        print(x, file=sys.stderr)
    if problems and os.environ.get("GITHUB_ACTIONS"):
        print("::error::" + "%0A".join(problems[:20]))
    print(f"{sum(len(x['files']) for x in manifest['archives'].values())} files compared with the manifest, {len(problems)} differences")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
