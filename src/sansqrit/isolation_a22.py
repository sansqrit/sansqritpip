"""Run untrusted .sq programs in a separate, restricted process.

Layers, each tested on its own:

1. The language guard refuses imports, underscore names and evaluation built-ins before anything runs.
2. The program runs in a new Python process with an empty environment, so tokens and keys of the caller are not there.
3. An audit hook in that process refuses sockets, new processes, native library loading, writes, and reads outside the
   Python installation. The hook cannot be removed once set.
4. The operating system limits memory and processes (a job object on Windows, resource limits on Linux and macOS);
   the caller stops the process at the time limit; output is capped.

This suits programs written in the Sansqrit language. An audit hook alone is not a boundary for hostile Python code, so
Python plugins must be approved first (see ``plugins_a23``). Hosted services should still add a container or VM.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

from .errors import ResourceLimitExceeded, SansqritError, SecurityError, ValidationError

_BOOT = "import sys; sys.path.insert(0, sys.argv[1]); from sansqrit.isolation_a22 import _child; _child()"
_REFUSED = ("socket.", "subprocess.", "shutil.", "winreg.", "ctypes.", "urllib.", "http.", "ftplib.", "smtplib.", "imaplib.", "poplib.",
            "telnetlib.", "nntplib.", "webbrowser.", "sqlite3.", "pty.", "_winapi.Create", "os.system", "os.exec", "os.spawn",
            "os.posix_spawn", "os.fork", "os.startfile", "os.remove", "os.rename", "os.mkdir", "os.rmdir", "os.link", "os.symlink",
            "os.chmod", "os.chown", "os.truncate", "os.putenv", "os.unsetenv", "os.kill", "os.utime", "os.chdir", "tempfile.",
            "sys.remote_exec", "gc.get_objects", "gc.get_referrers", "gc.get_referents", "sys._getframe.f_back")


class _Capped(io.StringIO):
    def __init__(self, limit: int):
        super().__init__()
        self.left = limit

    def write(self, text):
        self.left -= len(text)
        if self.left < 0:
            raise ResourceLimitExceeded("the program printed more than its output limit")
        return super().write(text)


def _windows_job(memory: int, *, alone: bool) -> None:
    """Put this process into a job object with a memory limit; ``alone`` also forbids it to start others."""
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("LimitFlags", wintypes.DWORD), ("c", ctypes.c_size_t), ("d", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD), ("e", ctypes.c_size_t), ("f", wintypes.DWORD), ("g", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("io", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("h", ctypes.c_size_t), ("i", ctypes.c_size_t)]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = kernel.CreateJobObjectW(None, None)
    info = Extended()
    info.Basic.LimitFlags = 0x100 | (0x8 if alone else 0)  # process memory, active process count
    info.Basic.ActiveProcessLimit = int(alone)
    info.ProcessMemoryLimit = memory
    if not job or not kernel.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)) \
            or not kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess()):
        raise SecurityError(f"the memory limit could not be applied (Windows error {ctypes.get_last_error()})")


def cap_memory(more: int) -> bool:
    """Let this process use at most ``more`` bytes in addition to what it has now. False where the system has no such limit (macOS)."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD), *((k, ctypes.c_size_t) for k in ("peak", "set", "a", "b", "c", "d", "commit", "peak_commit"))]
        kernel, now = ctypes.WinDLL("kernel32", use_last_error=True), Counters()
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        if not kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(now), ctypes.sizeof(now)):
            raise SecurityError("the memory of this process could not be read")
        _windows_job(now.commit + more, alone=False)
        return True
    if not os.path.exists("/proc/self/statm"):
        return False
    import resource
    with open("/proc/self/statm", encoding="ascii") as f:
        size = int(f.read().split()[0]) * resource.getpagesize() + more
    hard = resource.getrlimit(resource.RLIMIT_AS)[1]
    size = size if hard == resource.RLIM_INFINITY else min(size, hard)
    resource.setrlimit(resource.RLIMIT_AS, (size, size))
    return True


def _limit_process(memory: int, seconds: float) -> str:
    """Ask the operating system to cap this process. Returns the mechanism used."""
    if os.name == "nt":
        _windows_job(memory, alone=True)
        return "windows job object"
    import resource
    used = resource.getrusage(resource.RUSAGE_SELF)
    cpu = int(used.ru_utime + used.ru_stime + seconds) + 2
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    try:
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    except (ValueError, OSError):
        if sys.platform != "darwin":  # macOS does not enforce an address-space limit
            raise
        return "resource limits without a memory cap"
    return "resource limits"


def _install_hook(roots: list[str]) -> None:
    norm, separator = os.path.normcase, os.sep
    allowed = tuple(norm(os.path.abspath(r)).rstrip("\\/") + separator for r in roots)
    abspath, fspath, fsdecode = os.path.abspath, os.fspath, os.fsdecode
    writing = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    refused = _REFUSED

    def inside(path) -> bool:
        return (norm(abspath(fsdecode(fspath(path)))) + separator).startswith(allowed)

    def hook(event, args):
        if event == "open":
            path, mode, flags = args
            if isinstance(path, int):
                return
            if (isinstance(mode, str) and set(mode) & set("wax+")) or (isinstance(flags, int) and flags & writing) or not inside(path):
                raise SecurityError(f"isolated programs may not open {fsdecode(fspath(path))!r}", code="SQ-704")
        elif event in ("os.listdir", "os.scandir"):
            if args[0] is None or not inside(args[0]):
                raise SecurityError("isolated programs may not list this folder", code="SQ-704")
        elif event.startswith(refused):
            raise SecurityError(f"isolated programs may not use {event}", code="SQ-704")
    sys.addaudithook(hook)


def _plain(value, depth: int = 0):
    """JSON form of a result value, or None when it has none."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if depth < 6 and isinstance(value, (list, tuple)):
        return [_plain(v, depth + 1) for v in value]
    if depth < 6 and isinstance(value, dict):
        return {str(k): _plain(v, depth + 1) for k, v in value.items()}
    if hasattr(value, "tolist"):
        return _plain(value.tolist(), depth + 1)
    if isinstance(value, complex):
        return [value.real, value.imag]
    return None


def _child() -> None:
    real = sys.stdout
    job = json.loads(sys.stdin.read())
    reply: dict = {}
    try:
        import sansqrit
        from sansqrit import dsl
        env = dsl.make_globals()
        # Modules the language loads on demand are loaded now, while native libraries may still be opened.
        for name in ("circuit", "engine", "sparse", "mps", "density", "stabilizer", "algorithms", "qec", "planner", "optimizer", "quantum"):
            __import__(f"sansqrit.{name}")
        for name in ("numpy", "numpy.random", "numpy.linalg", "scipy.linalg", "scipy.optimize", "scipy.sparse.linalg"):
            __import__(name)
        roots = [sys.base_prefix, sys.prefix, sys.base_exec_prefix, os.path.dirname(os.path.abspath(sansqrit.__file__))]
        limits = _limit_process(job["memory"], job["seconds"])
        reply["limits"] = limits
        _install_hook(roots)
        real.write("ready\n")
        real.flush()
        output = _Capped(job["output"])
        sys.stdout = sys.stderr = output
        before = set(env)
        dsl.run_code(job["source"], filename=job["name"], env=env)
        values = {k: v for k, v in env.items() if k not in before and not k.startswith("_") and not callable(v)}
        reply["values"] = {k: _plain(v) for k, v in values.items()}
        reply["output"] = output.getvalue()
        text = json.dumps(reply)
        if len(text) > 4 * job["output"] + 4096:
            raise ResourceLimitExceeded("the program's results exceed its output limit")
    except BaseException as exc:  # everything is reported to the caller, including SystemExit
        kind = "limit" if isinstance(exc, (ResourceLimitExceeded, MemoryError, RecursionError)) else "security" if isinstance(exc, SecurityError) else "program"
        text = json.dumps({"error": {"kind": kind, "type": type(exc).__name__, "code": getattr(exc, "code", None), "message": str(exc)[:2000]}})
    real.write(text)
    real.flush()
    os._exit(0)


def run_isolated(source: str, *, seconds: float = 20.0, memory_bytes: int = 1 << 30, output_chars: int = 100_000, name: str = "<isolated>") -> dict:
    """Run a .sq program in a restricted process and return its printed output and plain variables.

    Raises ``SecurityError`` for a refused action, ``ResourceLimitExceeded`` for time, memory or output, and
    ``ValidationError`` for an ordinary program error. ``memory_bytes`` includes Python and NumPy (about 100 MB).
    """
    if not isinstance(source, str) or len(source) > 1 << 20:
        raise ValidationError("the program must be text of at most 1 MiB")
    if not 0.1 <= seconds <= 3600 or not 256 << 20 <= memory_bytes <= 64 << 30 or not 1 <= output_chars <= 10_000_000:
        raise ValidationError("limits out of range: 0.1..3600 s, 256 MiB..64 GiB, 1..10,000,000 characters")
    env = {"SANSQRIT_SANDBOX": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    if os.name == "nt":
        env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
    job = {"source": source, "name": str(name)[:200], "seconds": seconds, "memory": int(memory_bytes), "output": int(output_chars)}
    child = subprocess.Popen([sys.executable, "-I", "-B", "-c", _BOOT, str(Path(__file__).resolve().parents[1])], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, cwd=sys.base_prefix,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    expired = []

    def stop():
        expired.append(True)
        child.kill()
    # Importing NumPy and SciPy can be slow on a cold disk, so the program's own clock starts when the child says it is ready.
    clock = threading.Timer(120.0, stop)
    clock.start()
    try:
        try:
            child.stdin.write(json.dumps(job).encode())
            child.stdin.close()
        except OSError:
            pass  # the child has already ended; reported below
        ready = child.stdout.readline().strip() == b"ready"
        clock.cancel()
        clock = threading.Timer(seconds, stop)
        clock.start()
        text = child.stdout.read()
        child.wait()
    finally:
        clock.cancel()
        if child.poll() is None:
            child.kill()
            child.wait()
        child.stdout.close()
    if expired:
        raise ResourceLimitExceeded(f"the program did not finish within its time limit of {seconds} s" if ready else "the isolated process did not start")
    try:
        reply = json.loads(text)
    except ValueError:
        raise ResourceLimitExceeded(f"the isolated process ended without a result (exit code {child.returncode}); "
                                    "it probably ran out of memory or processor time") from None
    error = reply.get("error")
    if error:
        text = f"{error['type']}: {error['message']}"
        if error["kind"] == "security":
            raise SecurityError(text, code=error["code"] or "SQ-704")
        raise (ResourceLimitExceeded if error["kind"] == "limit" else ValidationError)(text)
    return reply


__all__ = ["run_isolated"]
