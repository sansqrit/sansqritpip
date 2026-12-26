"""Getting data in safely: checked addresses, checked files, paged web services, credentials that can change, offline runs.

    store = SecretStore({"erp": from_file("erp.token")})
    got = read_rest("https://api.example.com/orders", hosts=["api.example.com"], key="id", secret=store["erp"])
    got["rows"], got["report"]

    rows = load_checked("orders.xlsx")             # refuses macros, archive bombs, formulas and mislabelled files
    with offline(): ...                            # any connection to another computer raises an error
"""
from __future__ import annotations

import base64
import csv
import email.utils
import http.client
import io
import ipaddress
import json
import logging
import math
import os
import re
import socket
import ssl
import sys
import time
import urllib.parse
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .errors import ResourceLimitExceeded, SansqritError, SecurityError, ValidationError


def _unsafe(message: str) -> SecurityError:
    return SecurityError(message, code="SQ-707")


# ------------------------------------------------------------------ addresses
@dataclass(frozen=True)
class CheckedUrl:
    scheme: str
    host: str
    port: int
    target: str
    address: str

    @property
    def url(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"{self.scheme}://{host}:{self.port}{self.target}"


def _public(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%")[0])
    if isinstance(ip, ipaddress.IPv6Address):
        inner = ip.ipv4_mapped or ip.sixtofour or (ip.teredo[1] if ip.teredo else None)
        if inner is None and ip in ipaddress.ip_network("64:ff9b::/96"):
            inner = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        if inner is not None:
            return _public(str(inner))
    return ip.is_global and not ip.is_multicast and not ip.is_reserved


def check_url(url: str, *, hosts: Sequence[str], local: bool = False, resolve: Callable[[str, int], Iterable[str]] | None = None) -> CheckedUrl:
    """Accept an HTTPS address of a named host that leads to the public internet, and fix the network address to connect to.

    ``hosts`` lists allowed names, or ``.example.com`` for all names below it. Refused are other schemes and ports, user names in
    the address, bare network addresses, and names that lead to private, local or reserved networks. ``local=True`` allows this
    computer, for tests. Connecting to the fixed address means a name that changes its meaning in between has no effect.
    """
    if not isinstance(url, str) or len(url) > 4096 or re.search(r"[\x00-\x20\x7f\\]", url):
        raise _unsafe("the address contains characters that are not allowed")
    try:
        parts = urllib.parse.urlsplit(url)
        port = parts.port
        host = (parts.hostname or "").encode("idna").decode("ascii").lower().rstrip(".")
    except (ValueError, UnicodeError):
        raise _unsafe("the address is malformed") from None
    here = local and host in ("127.0.0.1", "localhost", "::1")
    if parts.scheme != "https" and not (here and parts.scheme == "http"):
        raise _unsafe(f"the scheme {parts.scheme!r} is not allowed; use https")
    if parts.username is not None or parts.password is not None:
        raise _unsafe("user names and passwords do not belong in an address")
    if not host or not any(host == h.lower() or h.startswith(".") and host.endswith(h.lower()) for h in hosts):
        raise _unsafe(f"the host {host!r} is not on the list of allowed hosts")
    port = port if port is not None else 443 if parts.scheme == "https" else 80
    if port != 443 and not here:
        raise _unsafe(f"port {port} is not allowed")
    if not here:
        if host == "localhost" or host.endswith(".localhost"):
            raise _unsafe("this computer is only allowed with local=True")
        try:
            ipaddress.ip_address(host)
        except ValueError:
            if re.fullmatch(r"[0-9.]+|0x[0-9a-f.x]+", host):
                raise _unsafe("a network address is not allowed in place of a host name") from None
        else:
            raise _unsafe("a network address is not allowed in place of a host name")
    try:
        found = list(resolve(host, port) if resolve else dict.fromkeys(i[4][0] for i in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)))
    except OSError as exc:
        raise ValidationError(f"the host {host!r} was not found") from exc
    if not found or not here and not all(map(_public, found)):
        raise _unsafe(f"the host {host!r} leads to a network that is not public")
    if here and not all(ipaddress.ip_address(a).is_loopback for a in found):
        raise _unsafe("the local name does not lead to this computer")
    return CheckedUrl(parts.scheme, host, port, (parts.path or "/") + (f"?{parts.query}" if parts.query else ""), found[0])


class _Pinned(http.client.HTTPConnection):
    def __init__(self, to: CheckedUrl, timeout: float):
        super().__init__(to.host, to.port, timeout=timeout)
        self._to = to

    def connect(self) -> None:
        self.sock = socket.create_connection((self._to.address, self._to.port), self.timeout)
        if self._to.scheme == "https":
            self.sock = ssl.create_default_context().wrap_socket(self.sock, server_hostname=self._to.host)


def download(to: CheckedUrl, *, headers: Mapping[str, str] | None = None, timeout: float = 20.0, max_bytes: int = 16 << 20) -> tuple[int, dict[str, str], bytes]:
    """Status, headers and content of a checked address. Redirects are not followed; ``timeout`` covers the whole transfer."""
    end = time.monotonic() + timeout
    c = _Pinned(to, timeout)
    try:
        c.request("GET", to.target, headers={"User-Agent": "sansqrit", "Accept-Encoding": "identity", **(headers or {})})
        r = c.getresponse()
        if r.status in (301, 302, 303, 307, 308):
            raise _unsafe("the server redirects to another address; name that address directly if you trust it")
        parts, size = [], 0
        while block := r.read1(65536):
            size += len(block)
            if size > max_bytes:
                raise ResourceLimitExceeded(f"the answer is larger than {max_bytes} bytes")
            if time.monotonic() > end:
                raise TimeoutError("the transfer took too long")
            parts.append(block)
        return r.status, {k.lower(): v for k, v in r.getheaders()}, b"".join(parts)
    finally:
        c.close()


# ------------------------------------------------------------------ credentials
def from_env(name: str) -> Callable[[], str]:
    return lambda: os.environ[name]


def from_file(path) -> Callable[[], str]:
    """A file with the credential alone, as container platforms provide it. It is read again for each use."""
    return lambda: Path(path).read_text(encoding="utf-8").strip()


class Secret:
    """A named credential. It never appears in text, copies or stored data; ``use()`` gives the current value."""

    __slots__ = ("name", "_store")

    def __init__(self, name: str, store: "SecretStore"):
        self.name, self._store = name, store

    def use(self) -> str:
        return self._store._read(self.name)

    def __repr__(self) -> str:
        return f"Secret({self.name!r}, hidden)"

    __str__ = __repr__

    def __reduce__(self):
        raise SecurityError("a credential cannot be copied or stored")


class SecretStore:
    """Credentials by name, read from their source at every use, so that a new value works without a change of the program.

    A source is a function without arguments: ``from_env``, ``from_file``, or one that asks the vault you use. The store
    remembers the values that were used, to remove them from logs (``filter()``) and to refuse data that contains them (``check``).
    """

    def __init__(self, sources: Mapping[str, Callable[[], str]]):
        self._sources, self._seen = dict(sources), {k: [] for k in sources}

    def __getitem__(self, name: str) -> Secret:
        if name not in self._sources:
            raise ValidationError(f"there is no credential named {name!r}")
        return Secret(name, self)

    def _read(self, name: str) -> str:
        try:
            value = self._sources[name]()
        except Exception as exc:
            raise SecurityError(f"the credential {name!r} could not be read ({type(exc).__name__})") from None
        if not isinstance(value, str) or not 8 <= len(value) <= 65536 or re.search(r"[\r\n\x00]", value):
            raise SecurityError(f"the credential {name!r} must be one line of at least 8 characters")
        if value not in self._seen[name]:
            self._seen[name].append(value)
        return value

    def versions(self, name: str) -> int:
        """How many different values were used so far."""
        return len(self._seen[name])

    def _forms(self) -> list[str]:
        out = set()
        for values in self._seen.values():
            for v in values:
                raw = v.encode()
                out |= {v, urllib.parse.quote(v, safe=""), json.dumps(v)[1:-1], base64.b64encode(raw).decode().rstrip("="), base64.urlsafe_b64encode(raw).decode().rstrip("="), raw.hex()}
        return sorted(out, key=len, reverse=True)

    def clean(self, text: str) -> str:
        for form in self._forms():
            text = text.replace(form, "[removed]")
        return text

    def check(self, data: Any) -> Any:
        """Return the data unchanged, or raise SecurityError if a credential is in it. Call it before anything is stored."""
        stack, seen = [data], set()
        while stack:
            x = stack.pop()
            if isinstance(x, (Mapping, list, tuple, set, frozenset)):
                if id(x) not in seen:
                    seen.add(id(x))
                    stack.extend([*x.keys(), *x.values()] if isinstance(x, Mapping) else x)
                continue
            text = x if isinstance(x, str) else x.decode("utf-8", "replace") if isinstance(x, (bytes, bytearray)) else str(x)
            if self.clean(text) != text:
                raise SecurityError("the data contains a credential and must not be stored")
        return data

    def filter(self) -> logging.Filter:
        store = self

        class Clean(logging.Filter):
            def filter(self, record):
                try:
                    text = record.getMessage()
                except (TypeError, ValueError):
                    text = "[log message with wrong arguments removed]"
                record.msg, record.args = store.clean(text), ()
                if record.exc_info:
                    record.exc_text = store.clean(logging.Formatter().formatException(record.exc_info))
                    record.exc_info = None
                return True

        return Clean()


# ------------------------------------------------------------------ paged services
def _pause(headers: Mapping[str, str], attempt: int, now: Callable[[], float]) -> float:
    value = headers.get("retry-after", "").strip()
    if value.isdigit():
        return float(value)
    try:
        return max(0.0, email.utils.parsedate_to_datetime(value).timestamp() - now())
    except (TypeError, ValueError):
        return min(60.0, 0.5 * 2 ** attempt)


def _strict_json(data: bytes) -> Any:
    def once(pairs):
        d = dict(pairs)
        if len(d) != len(pairs):
            raise ValueError("a name occurs twice")
        return d

    def refuse(x):
        raise ValueError(f"{x} is not a number")

    return json.loads(data.decode("utf-8"), object_pairs_hook=once, parse_constant=refuse)


def read_rest(url: str, *, hosts: Sequence[str], key: str, rows: str = "items", next: str = "next", cursor: str | None = None, secret: Secret | None = None, on_conflict: str = "error", max_requests: int = 1000, max_rows: int = 100_000,
              max_wait: float = 300.0, timeout: float = 20.0, local: bool = False, sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """Read all pages of a JSON service. Each row is returned once, however often requests are repeated or pages overlap.

    A page is an object with the list ``rows`` and, if there are more, ``next``: the address of the next page on an allowed host,
    or a value for the query parameter ``cursor``. Answers 429, 502, 503 and 504 and broken connections are repeated after the
    time the server asks for (``Retry-After``), or after growing pauses, until ``max_wait`` seconds of waiting are used up. After
    401 the credential is read again once. If ``key`` returns with other content, that is an error, unless ``on_conflict="last"``.
    """
    if on_conflict not in ("error", "last"):
        raise ValidationError("on_conflict must be 'error' or 'last'")
    out: dict[Any, dict[str, Any]] = {}
    report = {"pages": 0, "requests": 0, "repeated": 0, "waited": 0.0, "duplicates": 0, "updated": 0}
    at, seen = url, set()
    while True:
        if at in seen:
            raise ValidationError("the pages refer to each other in a circle")
        seen.add(at)
        attempt, renewed = 0, False
        while True:
            if report["requests"] >= max_requests:
                raise ResourceLimitExceeded(f"more than {max_requests} requests are needed")
            report["requests"] += 1
            to = check_url(at, hosts=hosts, local=local)
            headers = {"Accept": "application/json"} | ({"Authorization": f"Bearer {secret.use()}"} if secret else {})
            try:
                status, got, data = download(to, headers=headers, timeout=timeout)
            except (OSError, http.client.HTTPException) as exc:
                if isinstance(exc, (ssl.SSLCertVerificationError, SansqritError)):
                    raise
                status, got, data = 503, {}, b""
            if status == 200:
                break
            if status == 401 and secret and not renewed:
                renewed = True
                continue
            if status not in (429, 502, 503, 504):
                raise ValidationError(f"the service answered {status}", details={"status": status, **report})
            wait = _pause(got, attempt, time.time)
            if report["waited"] + wait > max_wait:
                raise ResourceLimitExceeded(f"the service asks to wait longer than the limit of {max_wait:g} s", details=report)
            report["waited"] += wait
            report["repeated"] += 1
            attempt += 1
            sleep(wait)
        try:
            page = _strict_json(data)
            items = page[rows]
            if not isinstance(items, list) or any(not isinstance(r, dict) or not isinstance(r[key], (str, int)) for r in items):
                raise ValueError("wrong layout")
        except (ValueError, KeyError, TypeError, RecursionError):
            raise ValidationError(f"the page is not an object with a list {rows!r} of rows that have {key!r}") from None
        report["pages"] += 1
        for r in items:
            old = out.get(r[key])
            if old == r:
                report["duplicates"] += 1
                continue
            if old is not None:
                if on_conflict == "error":
                    raise ValidationError(f"{key} {r[key]!r} came twice with different content")
                report["updated"] += 1
            out[r[key]] = r
            if len(out) > max_rows:
                raise ResourceLimitExceeded(f"more than {max_rows} rows")
        more = page.get(next)
        if more is None or more == "":
            return {"rows": list(out.values()), "report": report}
        if not isinstance(more, (str, int)):
            raise ValidationError(f"{next!r} must be text")
        if cursor is None:
            at = urllib.parse.urljoin(at, str(more))
        else:
            parts = urllib.parse.urlsplit(url)
            query = [(k, v) for k, v in urllib.parse.parse_qsl(parts.query, keep_blank_values=True) if k != cursor]
            at = urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode([*query, (cursor, str(more))])))


# ------------------------------------------------------------------ files
_MAGIC = {b"PK\x03\x04": "zip", b"PK\x05\x06": "zip", b"MZ": "program", b"\x7fELF": "program", b"PAR1": "parquet", b"\xd0\xcf\x11\xe0": "old office file", b"%PDF": "pdf", b"\x1f\x8b": "gzip"}


def _zip_problems(path: Path, max_unpacked: int) -> list[str]:
    bad = []
    try:
        with zipfile.ZipFile(path) as z:
            infos = z.infolist()
            names = [i.filename for i in infos]
            total = sum(i.file_size for i in infos)
            if len(infos) > 5000:
                return ["the workbook has more than 5000 parts"]
            if total > max_unpacked or any(i.file_size > 1 << 20 and i.file_size > 200 * max(1, i.compress_size) for i in infos):
                return ["the workbook unpacks to far more than its size"]
            if len(set(names)) != len(names) or any(n.startswith(("/", "\\")) or ".." in re.split(r"[/\\]", n) or ":" in n for n in names):
                bad.append("the workbook has parts with unsafe names")
            if any(i.flag_bits & 1 for i in infos):
                return bad + ["the workbook is encrypted"]
            if "[Content_Types].xml" not in names or not any(n.startswith("xl/") for n in names):
                return bad + ["the file is an archive but not a workbook"]
            low = [n.lower() for n in names]
            if any("vbaproject" in n or n.startswith(("xl/macrosheets", "xl/activex", "xl/embeddings")) for n in low):
                bad.append("the workbook contains macros or embedded objects")
            if any(n.startswith("xl/externallinks") or n == "xl/connections.xml" for n in low):
                bad.append("the workbook refers to other files or connections")
            for i in infos:
                if i.filename.lower().endswith((".xml", ".rels")):
                    with z.open(i) as f:
                        tail = b""
                        head = f.read(4)
                        if head[:2] in (b"\xff\xfe", b"\xfe\xff") or b"\0" in head:
                            bad.append("a part of the workbook is not UTF-8")
                            continue
                        while block := f.read(1 << 16):
                            if b"<!doctype" in (tail + block).lower() or b"<!entity" in (tail + block).lower():
                                bad.append("a part of the workbook declares XML entities")
                                break
                            if i.filename.startswith("xl/worksheets/") and re.search(rb"<f[ >]", tail + block) and "formulas" not in bad:
                                bad.append("formulas")
                            tail = block[-16:]
    except (zipfile.BadZipFile, OSError, RuntimeError, NotImplementedError, EOFError, ValueError):
        return ["the workbook is damaged"]
    return list(dict.fromkeys(bad))


def _is_formula(cell: str) -> bool:
    cell = cell.strip()
    if not cell or cell[0] not in "=+-@":
        return False
    try:
        float(cell.replace(",", "").replace(" ", ""))
        return False
    except ValueError:
        return len(cell) > 1


def check_file(path, *, max_bytes: int = 64 << 20, max_unpacked: int = 512 << 20, formulas: str = "refuse") -> dict[str, Any]:
    """Look for known attacks in a table file before it is read: CSV, TSV, JSON, NDJSON, XLSX or Parquet.

    Found are content that does not match the ending, archive bombs, macros, links to other files, XML entities, encrypted or
    damaged workbooks, very deep JSON, repeated names, and cells that a spreadsheet would execute (``formulas="keep"`` allows
    these). This is not a virus scanner.
    """
    p = Path(path)
    if formulas not in ("refuse", "keep"):
        raise ValidationError("formulas must be 'refuse' or 'keep'")
    if p.is_symlink() or not p.is_file():
        raise _unsafe("the file does not exist or is not a regular file")
    size, kind = p.stat().st_size, p.suffix.lower().lstrip(".")
    if size > max_bytes:
        raise ResourceLimitExceeded(f"the file has {size} bytes, more than {max_bytes}")
    if kind not in ("csv", "tsv", "json", "ndjson", "jsonl", "xlsx", "parquet"):
        raise _unsafe(f"files of the type {kind!r} are not accepted")
    with p.open("rb") as f:
        head = f.read(8)
    found = next((v for k, v in _MAGIC.items() if head.startswith(k)), "text")
    wanted = {"xlsx": "zip", "parquet": "parquet"}.get(kind, "text")
    problems: list[str] = []
    if found != wanted:
        problems.append(f"the content is {found}, not {kind}")
    elif kind == "xlsx":
        problems = _zip_problems(p, max_unpacked)
    elif kind == "parquet":
        with p.open("rb") as f:
            f.seek(max(0, size - 8))
            end = f.read()
        if end[-4:] != b"PAR1" or int.from_bytes(end[:4], "little") > size - 12:
            problems.append("the file is cut off or damaged")
    else:
        try:
            text = p.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            text = ""
            problems.append("the text is not UTF-8")
        if "\0" in text:
            problems.append("the text contains zero bytes")
        elif kind in ("csv", "tsv"):
            try:
                for n, row in enumerate(csv.reader(io.StringIO(text, newline=""), delimiter="\t" if kind == "tsv" else ",", strict=True), 1):
                    if len(row) > 10_000:
                        problems.append(f"line {n} has more than 10,000 columns")
                        break
                    if any(_is_formula(part) for cell in row for part in (cell, *re.split("[;\t]", cell)[1:])):
                        problems.append("formulas")
                        break
            except csv.Error as exc:
                problems.append(f"the table is malformed: {exc}")
        else:
            for n, part in enumerate(text.splitlines() if kind != "json" else [text], 1):
                if not part.strip():
                    continue
                depth = top = 0
                for c in re.sub(r'"(?:[^"\\]|\\.)*"', "", part):
                    depth += (c in "[{") - (c in "]}")
                    top = max(top, depth)
                if top > 64:
                    problems.append("the JSON is nested more than 64 levels deep")
                    break
                try:
                    _strict_json(part.encode())
                except (ValueError, RecursionError) as exc:
                    problems.append(f"the JSON is not valid: {exc}"[:200])
                    break
    if "formulas" in problems:
        problems.remove("formulas")
        if formulas == "refuse":
            problems.append("the table contains cells that a spreadsheet would execute")
    if problems:
        raise _unsafe("; ".join(problems))
    return {"type": kind, "bytes": size, "problems": []}


def load_checked(path, *, sheet: str | int | None = None, **limits: Any) -> list[dict[str, Any]]:
    """``check_file`` and then ``load_table``."""
    from .data_io import load_table
    check_file(path, **limits)
    return load_table(str(path), sheet=sheet)


# ------------------------------------------------------------------ offline
_blocked: list[list[str]] = []
_hooked = False


def _is_here(address: Any) -> bool:
    if not isinstance(address, tuple):
        return True  # a local socket file
    host = address[0]
    if host in (None, "", "localhost"):
        return True
    try:
        return ipaddress.ip_address(str(host).split("%")[0]).is_loopback
    except ValueError:
        return False


def _hook(event: str, args: tuple) -> None:
    if not _blocked or event not in ("socket.connect", "socket.sendto", "socket.sendmsg", "socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr"):
        return
    address = args[1] if event in ("socket.connect", "socket.sendto", "socket.sendmsg") else (args[0].decode("ascii", "replace") if isinstance(args[0], bytes) else args[0],)
    if address is not None and not _is_here(address):
        for log in _blocked:
            log.append(event)
        raise SecurityError("connections to other computers are blocked in offline mode", code="SQ-708")


@contextmanager
def offline():
    """Block connections and name look-ups to other computers in this process, in all threads and libraries that use Python sockets.

    Yields a list that collects blocked attempts, also those that a library hides. Other processes and compiled code with its own
    network functions are not covered; use a firewall for those.
    """
    global _hooked
    if not _hooked:
        sys.addaudithook(_hook)
        _hooked = True
    log: list[str] = []
    _blocked.append(log)
    try:
        yield log
    finally:
        _blocked[:] = [x for x in _blocked if x is not log]


# Results of the reference workload, recorded once and compared in every installation.
REFERENCE = {"knapsack": 9.0, "linear_program": -5.0, "maxcut": 4.0, "routing": 19.342618, "bell": [0.5, 0.0, 0.0, 0.5], "ghz_energy": 2.0, "qasm_gates": 3}


def deployment_check() -> dict[str, Any]:
    """Run a small reference workload without network access and compare it with recorded results.

    It covers planning functions, circuits, exports and simulation, and needs only the base installation. Run it after an
    installation: ``python -m sansqrit.fetch_a26``.
    """
    from . import __version__, registry
    from .quantum import CircuitIR, Estimator, PauliSum
    run = registry.REGISTRY.run
    t = time.perf_counter()
    with offline() as attempts:
        c = CircuitIR(3).h(0).cx(0, 1).cx(1, 2)
        bell = CircuitIR(2).h(0).cx(0, 1).probabilities()
        got = {
            "knapsack": run("optimization.knapsack", values=[6, 5, 4], weights=[3, 2, 2], capacity=4).objective,
            "linear_program": run("optimization.linear_program", c=[-1.0, -2.0], A_ub=[[1.0, 1.0], [1.0, 3.0]], b_ub=[4.0, 6.0]).objective,
            "maxcut": run("optimization.maxcut", edges=[(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)], seed=1).objective,
            "routing": run("logistics.vehicle_routing", locations=[(0, 0), (2, 1), (1, 3), (4, 2), (3, 4)], demands=[0, 1, 2, 1, 2], vehicles=[3, 3]).objective,
            "bell": [bell.get(k, 0.0) for k in ("00", "01", "10", "11")],
            "ghz_energy": float(Estimator().run(c, PauliSum(3, {"ZZI": 1.0, "IZZ": 1.0})).values[0]),
            "qasm_gates": sum(line.startswith(("h ", "cx ")) for line in c.to_qasm2().splitlines()),
        }
    flat = lambda v: v if isinstance(v, list) else [v]
    wrong = [k for k in REFERENCE if len(flat(got[k])) != len(flat(REFERENCE[k])) or any(not math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6) for a, b in zip(flat(got[k]), flat(REFERENCE[k])))]
    return {"ok": not wrong and not attempts, "version": __version__, "python": sys.version.split()[0], "platform": sys.platform, "results": got, "different": wrong, "blocked_connections": attempts, "seconds": time.perf_counter() - t}


__all__ = ["CheckedUrl", "check_url", "download", "from_env", "from_file", "Secret", "SecretStore", "read_rest", "check_file", "load_checked", "offline", "REFERENCE", "deployment_check"]

if __name__ == "__main__":
    result = deployment_check()
    print(json.dumps(result, indent=1))
    raise SystemExit(0 if result["ok"] else 1)
