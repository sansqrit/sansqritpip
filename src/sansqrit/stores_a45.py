"""Versioned objects and time series, read without changing them (DATA-008, DATA-015).

    obj = read_object("lab", "runs/a.csv", endpoint="http://localhost:9000")        # S3 and compatible servers
    read_object("lab", "runs/a.csv", version_id=obj["version_id"], expect_sha256=obj["sha256"], endpoint=...)

    series = read_series("http://localhost:8086", "org", "bucket", "power", "kw", start="2026-01-01T00:00:00Z",
                         stop="2026-02-01T00:00:00Z")                              # InfluxDB 2; token from INFLUXDB_TOKEN
"""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import math
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any, Mapping

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError, VerificationError

__all__ = ["read_object", "read_series"]


# ---------------------------------------------------------------- object storage
def read_object(bucket: str, key: str, *, version_id: str | None = None, expect_sha256: str | None = None,
                endpoint: str | None = None, client: Any = None, max_bytes: int = 100_000_000) -> dict[str, Any]:
    """One version of one object with its SHA-256. The bucket must keep versions, so that the read can be repeated."""
    if client is None:
        try:
            import boto3
        except ImportError:
            raise FeatureNotAvailableError("reading object storage needs the package boto3") from None
        client = boto3.client("s3", endpoint_url=endpoint)  # credentials come from the usual boto3 places
    if not bucket or not key:
        raise ValidationError("name a bucket and a key")
    arguments = {"Bucket": bucket, "Key": key, "ChecksumMode": "ENABLED"}
    if version_id is not None:
        arguments["VersionId"] = version_id
    try:
        response = client.get_object(**arguments)
    except Exception as e:  # botocore raises its own types
        raise ValidationError(f"the object cannot be read: {type(e).__name__}: {e}") from None
    body = response["Body"]
    try:
        if response.get("ContentLength", 0) > max_bytes:
            raise ResourceLimitExceeded(f"the object is larger than {max_bytes} bytes")
        data = body.read(max_bytes + 1)
    finally:
        body.close()
    if len(data) > max_bytes:
        raise ResourceLimitExceeded(f"the object is larger than {max_bytes} bytes")
    got = response.get("VersionId")
    if got in (None, "null"):
        raise ValidationError("this bucket does not keep versions, so the read could not be repeated; switch versioning on")
    if version_id is not None and got != version_id:
        raise VerificationError("the server returned another version than the one asked for")
    if len(data) != response.get("ContentLength", len(data)):
        raise VerificationError("the object arrived incomplete")
    digest = hashlib.sha256(data).hexdigest()
    stored = response.get("ChecksumSHA256")
    if stored and "-" not in stored and base64.b64decode(stored).hex() != digest:
        raise VerificationError("the content does not match the checksum kept by the server")
    if expect_sha256 is not None and digest != expect_sha256.lower():
        raise VerificationError("the content is not the one recorded before")
    return {"bucket": bucket, "key": key, "version_id": got, "bytes": len(data), "sha256": digest,
            "server_checksum_verified": bool(stored and "-" not in stored), "data": data}


# ---------------------------------------------------------------- time series
_TIME = re.compile(r"(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d):(\d\d)(?:\.(\d{1,9}))?(Z|[+-]\d\d:\d\d)")


def _nanoseconds(text: str) -> int:
    """RFC 3339 time as whole nanoseconds since 1970; no precision is dropped."""
    m = _TIME.fullmatch(text) if isinstance(text, str) else None
    if not m:
        raise ValidationError(f"not an RFC 3339 time with a zone: {text!r}")
    zone = "+00:00" if m[8] == "Z" else m[8]
    try:
        moment = datetime.fromisoformat(f"{m[1]}-{m[2]}-{m[3]}T{m[4]}:{m[5]}:{m[6]}{zone}")
    except ValueError as e:
        raise ValidationError(f"{text!r}: {e}") from None
    elapsed = moment - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return (elapsed.days * 86_400 + elapsed.seconds) * 1_000_000_000 + int((m[7] or "").ljust(9, "0"))


def _intervals(times: list[int]) -> dict[str, Any]:
    steps = sorted(b - a for a, b in zip(times, times[1:]))
    if not steps:
        return {"typical_ns": None, "shortest_ns": None, "longest_ns": None, "regular": None, "gaps": []}
    typical = steps[(len(steps) - 1) // 2]
    gaps = [{"after_ns": a, "length_ns": b - a} for a, b in zip(times, times[1:]) if b - a > 1.5 * typical]
    return {"typical_ns": typical, "shortest_ns": steps[0], "longest_ns": steps[-1], "regular": steps[0] == steps[-1], "gaps": gaps[:1000]}


def _rows(text: str):
    """Rows of the annotated CSV of InfluxDB 2: a new header follows every blank line."""
    header: list[str] | None = None
    for row in csv.reader(io.StringIO(text)):
        if not row:
            header = None
        elif row[0].startswith("#"):
            continue
        elif header is None:
            header = row
        else:
            yield dict(zip(header, row))


def read_series(url: str, org: str, bucket: str, measurement: str, field: str, *, start: str, stop: str,
                tags: Mapping[str, str] | None = None, token: str | None = None, max_points: int = 1_000_000,
                seconds: float = 60.0) -> dict[str, Any]:
    """Stored points of one field, per tag set, with their exact times and the sampling intervals. Nothing is resampled."""
    if not url.startswith(("http://", "https://")):
        raise ValidationError("give an http or https address")
    host = urllib.parse.urlsplit(url).hostname
    if url.startswith("http://") and host not in ("localhost", "127.0.0.1", "::1"):
        raise ValidationError("the token is sent only over https")
    token = token or os.environ.get("INFLUXDB_TOKEN")
    if not token:
        raise ValidationError("give a token or set INFLUXDB_TOKEN")
    first, last = _nanoseconds(start), _nanoseconds(stop)
    if not first < last:
        raise ValidationError("start must be before stop")
    quote = lambda text: json.dumps(str(text), ensure_ascii=False).replace("${", "\\${")  # a Flux string, never code
    conditions = [f"r._measurement == {quote(measurement)}", f"r._field == {quote(field)}",
                  *(f"r[{quote(k)}] == {quote(v)}" for k, v in (tags or {}).items())]
    query = (f"from(bucket: {quote(bucket)}) |> range(start: {start}, stop: {stop}) "
             f"|> filter(fn: (r) => {' and '.join(conditions)}) |> limit(n: {int(max_points) + 1})")
    body = json.dumps({"query": query, "type": "flux", "dialect": {"header": True, "annotations": ["datatype", "group", "default"]}})
    request = urllib.request.Request(f"{url.rstrip('/')}/api/v2/query?org={urllib.parse.quote(org)}", data=body.encode(),
                                     headers={"Authorization": f"Token {token}", "Content-Type": "application/json", "Accept": "application/csv"})
    try:
        with _opener().open(request, timeout=seconds) as response:
            raw = response.read(200 * int(max_points) + 1_000_000)
    except urllib.error.HTTPError as e:
        raise ValidationError(f"the database refused the query with status {e.code}") from None
    except OSError as e:
        raise ValidationError(f"the database cannot be reached: {e}") from None
    series: dict[tuple, dict[str, Any]] = {}
    total = 0
    for row in _rows(raw.decode("utf-8")):
        if "error" in row and "_time" not in row:
            raise ValidationError(f"the database reported: {row['error']}")
        labels = {k: v for k, v in row.items() if k and not k.startswith("_") and k not in ("result", "table")}
        entry = series.setdefault(tuple(sorted(labels.items())), {"tags": labels, "times_ns": [], "values": []})
        entry["times_ns"].append(_nanoseconds(row["_time"]))
        value: Any = row["_value"]
        try:
            value = int(value)
        except ValueError:
            try:
                value = float(value)
                if not math.isfinite(value):
                    value = row["_value"]
            except ValueError:
                pass
        entry["values"].append(value)
        total += 1
    if total > max_points:
        raise ResourceLimitExceeded(f"more than {max_points} points; narrow the time range")
    for entry in series.values():
        times = entry["times_ns"]
        if times != sorted(set(times)):
            raise VerificationError("the database returned times out of order or twice")
        entry.update(_intervals(times))
    digest = hashlib.sha256(json.dumps([[s["tags"], s["times_ns"], s["values"]] for _, s in sorted(series.items())]).encode())
    return {"series": [s for _, s in sorted(series.items())], "points": total, "checksum": digest.hexdigest()}


def _opener():
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args):  # a redirect could carry the token elsewhere
            return None

    return urllib.request.build_opener(NoRedirect)
