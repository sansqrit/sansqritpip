"""DATA-008 and DATA-015: versioned objects with checksums, time series with their exact times."""
import hashlib
import io
import os
import uuid

import pytest

from sansqrit.errors import ResourceLimitExceeded, ValidationError, VerificationError
from sansqrit.stores_a45 import _intervals, _nanoseconds, _rows, read_object, read_series
from servers_a45 import server, until


def test_object_store_refusals():
    class Client:
        def __init__(self, **response):
            self.response = response

        def get_object(self, **arguments):
            return {"Body": io.BytesIO(b"abc"), "ContentLength": 3, **self.response}

    assert read_object("b", "k", client=Client(VersionId="7"))["sha256"] == hashlib.sha256(b"abc").hexdigest()
    for client, error in ((Client(), ValidationError), (Client(VersionId="null"), ValidationError),
                          (Client(VersionId="7", ChecksumSHA256="AAAA"), VerificationError), (Client(VersionId="7", ContentLength=4), VerificationError)):
        with pytest.raises(error):
            read_object("b", "k", client=client)
    with pytest.raises(VerificationError):
        read_object("b", "k", client=Client(VersionId="7"), version_id="6")
    with pytest.raises(VerificationError):
        read_object("b", "k", client=Client(VersionId="7"), expect_sha256="0" * 64)
    with pytest.raises(ResourceLimitExceeded):
        read_object("b", "k", client=Client(VersionId="7"), max_bytes=2)
    with pytest.raises(ValidationError):
        read_object("", "k", client=Client())


def test_times_are_kept_to_the_nanosecond():
    assert _nanoseconds("1970-01-01T00:00:00.000000001Z") == 1
    assert _nanoseconds("2026-01-01T01:00:00.5+01:00") == _nanoseconds("2026-01-01T00:00:00Z") + 500_000_000
    for bad in ("2026-01-01", "2026-01-01T00:00:00", "2026-13-01T00:00:00Z", 5, "x\") |> drop()"):
        with pytest.raises(ValidationError):
            _nanoseconds(bad)
    i = _intervals([0, 10, 20, 50, 60])
    assert i["typical_ns"] == 10 and not i["regular"] and i["gaps"] == [{"after_ns": 20, "length_ns": 30}]
    assert _intervals([5])["typical_ns"] is None and _intervals([0, 10, 20])["regular"]
    text = "#datatype,string\r\n,result,table,_time,_value,site\r\n,_result,0,2026-01-01T00:00:00Z,1,a\r\n\r\n,result,table,_time,_value,room\r\n,_result,1,2026-01-01T00:00:01Z,2,b\r\n"
    assert [r.get("site") or r.get("room") for r in _rows(text)] == ["a", "b"]


def test_series_refusals():
    call = dict(start="2026-01-01T00:00:00Z", stop="2026-01-02T00:00:00Z")
    with pytest.raises(ValidationError):
        read_series("http://db.example:8086", "o", "b", "m", "f", token="t", **call)
    with pytest.raises(ValidationError):
        read_series("ftp://localhost", "o", "b", "m", "f", token="t", **call)
    with pytest.raises(ValidationError):
        read_series("http://127.0.0.1:9", "o", "b", "m", "f", start=call["stop"], stop=call["start"], token="t")
    with pytest.raises(ValidationError):
        read_series("http://127.0.0.1:9", "o", "b", "m", "f", token="t", seconds=2, **call)


def test_a_real_object_store():
    endpoint = server("SANSQRIT_S3")
    boto3 = pytest.importorskip("boto3")
    client = boto3.client("s3", endpoint_url=endpoint)
    bucket = "t" + uuid.uuid4().hex[:20]
    until(lambda: client.create_bucket(Bucket=bucket))
    with pytest.raises(ValidationError):  # no versions yet
        client.put_object(Bucket=bucket, Key="early", Body=b"x")
        read_object(bucket, "early", client=client)
    client.put_bucket_versioning(Bucket=bucket, VersioningConfiguration={"Status": "Enabled"})
    old = b"site,kw\na,1\n" * 1000
    client.put_object(Bucket=bucket, Key="runs/a.csv", Body=old, ChecksumAlgorithm="SHA256")
    first = read_object(bucket, "runs/a.csv", endpoint=endpoint)
    client.put_object(Bucket=bucket, Key="runs/a.csv", Body=b"changed", ChecksumAlgorithm="SHA256")
    again = read_object(bucket, "runs/a.csv", version_id=first["version_id"], expect_sha256=first["sha256"], client=client)
    assert again["data"] == old and first["sha256"] == hashlib.sha256(old).hexdigest() and first["server_checksum_verified"]
    newest = read_object(bucket, "runs/a.csv", client=client)
    assert newest["data"] == b"changed" and newest["version_id"] != first["version_id"]
    with pytest.raises(ValidationError):
        read_object(bucket, "missing", client=client)


def test_a_real_time_series_database():
    url = server("SANSQRIT_INFLUX")
    import urllib.request
    token, org, bucket = os.environ["INFLUXDB_TOKEN"], "lab", "data"
    name = "power" + uuid.uuid4().hex[:8]
    start = _nanoseconds("2026-03-01T00:00:00Z")
    times = [start + k * 1_000_000_000 + 7 for k in range(100) if not 40 <= k < 45]  # a hole of five seconds
    lines = [f"{name},site=a kw={i}.5 {t}" for i, t in enumerate(times)] + [f"{name},site=b\\ 2 kw=1i {start + 1}"]

    def write():
        request = urllib.request.Request(f"{url}/api/v2/write?org={org}&bucket={bucket}&precision=ns", data="\n".join(lines).encode(),
                                         headers={"Authorization": f"Token {token}"})
        urllib.request.urlopen(request, timeout=20).close()

    until(write)
    window = dict(start="2026-03-01T00:00:00Z", stop="2026-03-02T00:00:00Z")
    got = read_series(url, org, bucket, name, "kw", tags={"site": "a"}, **window)
    s = got["series"][0]
    assert s["times_ns"] == times and s["values"][:2] == [0.5, 1.5] and s["typical_ns"] == 1_000_000_000
    assert s["gaps"] == [{"after_ns": start + 39 * 1_000_000_000 + 7, "length_ns": 6_000_000_000}] and not s["regular"]
    both = read_series(url, org, bucket, name, "kw", **window)
    assert sorted(x["tags"]["site"] for x in both["series"]) == ["a", "b 2"] and both["points"] == 96
    assert read_series(url, org, bucket, name, "kw", **window)["checksum"] == both["checksum"]
    assert read_series(url, org, bucket, name, "kw", tags={"site": '") |> drop()'}, **window)["points"] == 0
    with pytest.raises(ResourceLimitExceeded):
        read_series(url, org, bucket, name, "kw", max_points=10, **window)
    with pytest.raises(ValidationError):
        read_series(url, org, bucket, name, "kw", token="wrong", **window)
