"""Signed function packages and a local index of them (REV-030). Needs the package ``cryptography``.

    private, public = new_key()
    build_package("my_functions", "out/acme.tools-1.0.sqpkg", name="acme.tools", version="1.0", private_key=private)
    publish(path, "index", trusted={"acme": public});  install("index", "acme.tools", "1.0", "target", trusted=...)

A package is a zip of files with a manifest (size and SHA-256 of each file) and an Ed25519 signature of the manifest.
Verification refuses a missing or wrong signature, an unknown signer, changed, extra, missing or repeated files and unsafe
paths, and nothing is written before the whole package passed. Installing copies files; it runs none of them. A valid
signature says who packed the files, not that they are safe. The index is a folder, not a hosted service.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, SecurityError, ValidationError

__all__ = ["build_package", "install", "new_key", "publish", "verify_package"]

_MANIFEST, _SIGNATURE, _SCHEMA = "sqpkg.json", "sqpkg.sig", "sansqrit.package/1"
_MAX_FILES, _MAX_BYTES = 1000, 20_000_000
_WINDOWS = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(10)), *(f"lpt{i}" for i in range(10))}


def _ed25519():
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import ed25519
    except ImportError:
        raise FeatureNotAvailableError("signing needs the package cryptography") from None
    return ed25519, serialization, InvalidSignature


def new_key() -> tuple[bytes, bytes]:
    """A new private and public key, 32 bytes each. Keep the private one secret; the library stores neither."""
    ed25519, serialization, _ = _ed25519()
    key = ed25519.Ed25519PrivateKey.generate()
    raw = serialization.Encoding.Raw
    return (key.private_bytes(raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()),
            key.public_key().public_bytes(raw, serialization.PublicFormat.Raw))


def _safe(name: str) -> bool:
    parts = name.split("/")
    return (bool(re.fullmatch(r"[A-Za-z0-9_.\-/]{1,200}", name)) and not name.startswith("/") and name not in (_MANIFEST, _SIGNATURE)
            and all(p and p not in (".", "..") and not p.endswith(".") and p.split(".")[0].lower() not in _WINDOWS for p in parts))


def _check_names(name: str, version: str) -> None:
    if not re.fullmatch(r"[a-z][a-z0-9_]*(\.[a-z0-9_]+){0,4}", name) or not re.fullmatch(r"\d+(\.\d+){0,3}", version):
        raise ValidationError("a name like acme.tools and a version like 1.0 are needed")


def build_package(folder, output, *, name: str, version: str, private_key: bytes) -> str:
    ed25519, _, _ = _ed25519()
    _check_names(name, version)
    folder = Path(folder)
    files = {}
    for p in sorted(folder.rglob("*")):
        if p.is_symlink():
            raise SecurityError(f"links are not packed: {p.name}")
        if p.is_file() and "__pycache__" not in p.parts:
            relative = p.relative_to(folder).as_posix()
            if not _safe(relative):
                raise ValidationError(f"unsafe file name: {relative}")
            files[relative] = p.read_bytes()
    if not files or len(files) > _MAX_FILES or sum(map(len, files.values())) > _MAX_BYTES:
        raise ResourceLimitExceeded(f"1 to {_MAX_FILES} files of together at most {_MAX_BYTES} bytes")
    manifest = json.dumps({"schema": _SCHEMA, "name": name, "version": version,
                           "files": {n: [len(b), hashlib.sha256(b).hexdigest()] for n, b in files.items()}}, sort_keys=True).encode()
    signature = ed25519.Ed25519PrivateKey.from_private_bytes(private_key).sign(manifest)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as z:
        for n, data in [(_MANIFEST, manifest), (_SIGNATURE, signature), *files.items()]:
            z.writestr(zipfile.ZipInfo(n, (2020, 1, 1, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)
    return hashlib.sha256(Path(output).read_bytes()).hexdigest()


def _open(path, trusted: Mapping[str, bytes]) -> tuple[dict[str, Any], str, dict[str, bytes]]:
    ed25519, _, InvalidSignature = _ed25519()
    if not trusted:
        raise ValidationError("name the public keys you trust")
    if Path(path).stat().st_size > 2 * _MAX_BYTES:
        raise ResourceLimitExceeded("the package is too large")
    try:
        with zipfile.ZipFile(path) as z:
            infos = z.infolist()
            names = [i.filename for i in infos]
            if len(names) != len({n.lower() for n in names}) or len(names) > _MAX_FILES + 2 or sum(i.file_size for i in infos) > _MAX_BYTES + 1_000_000:
                raise SecurityError("repeated file names, too many files or too much data")
            if _MANIFEST not in names or _SIGNATURE not in names:
                raise SecurityError("the package is not signed")
            manifest, signature = z.read(_MANIFEST), z.read(_SIGNATURE)
            signer = None
            for who, key in trusted.items():
                try:
                    ed25519.Ed25519PublicKey.from_public_bytes(key).verify(signature, manifest)
                    signer = who
                    break
                except InvalidSignature:
                    continue
            if signer is None:
                raise SecurityError("no trusted key made this signature")
            head = json.loads(manifest)
            if head.get("schema") != _SCHEMA:
                raise SecurityError("unknown package schema")
            _check_names(head["name"], head["version"])
            listed = head["files"]
            if set(names) - {_MANIFEST, _SIGNATURE} != set(listed):
                raise SecurityError("files were added or removed after signing")
            files = {}
            for n, (size, digest) in listed.items():
                if not _safe(n):
                    raise SecurityError(f"unsafe path in the package: {n}")
                data = z.read(n)
                if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
                    raise SecurityError(f"the file {n} was changed after signing")
                files[n] = data
    except zipfile.BadZipFile as e:
        raise SecurityError(f"the package is damaged: {e}") from e
    except (KeyError, TypeError, ValueError, RuntimeError) as e:
        raise SecurityError(f"the package is damaged: {e}") from e
    return head, signer, files


def verify_package(path, trusted: Mapping[str, bytes]) -> dict[str, Any]:
    head, signer, files = _open(path, trusted)
    return {"name": head["name"], "version": head["version"], "signer": signer, "files": sorted(files)}


def publish(path, index, *, trusted: Mapping[str, bytes]) -> dict[str, Any]:
    """Copy a verified package into the index folder. A published version is never replaced, and a name keeps its signer."""
    info = verify_package(path, trusted)
    home = Path(index) / info["name"]
    for existing in home.glob("*.sqpkg"):
        if verify_package(existing, trusted)["signer"] != info["signer"]:
            raise SecurityError(f"the name {info['name']} belongs to another signer")
    home.mkdir(parents=True, exist_ok=True)
    target = home / f"{info['version']}.sqpkg"
    try:
        with open(target, "xb") as out:
            out.write(Path(path).read_bytes())
    except FileExistsError:
        raise ValidationError(f"version {info['version']} is already published") from None
    return info


def install(index, name: str, version: str, destination, *, trusted: Mapping[str, bytes]) -> dict[str, Any]:
    """Verify again and unpack into ``destination/name-version``, which must not exist."""
    _check_names(name, version)
    head, signer, files = _open(Path(index) / name / f"{version}.sqpkg", trusted)
    if (head["name"], head["version"]) != (name, version):
        raise SecurityError("the package in this place claims to be another one")
    target = Path(destination) / f"{name}-{version}"
    if target.exists():
        raise ValidationError(f"{target.name} is already there")
    Path(destination).mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=destination, prefix=".installing-"))
    try:
        for n, data in files.items():
            p = staging.joinpath(*PurePosixPath(n).parts)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        os.rename(staging, target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return {"name": name, "version": version, "signer": signer, "path": str(target), "files": sorted(files)}
