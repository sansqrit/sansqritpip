"""DATA-011, DATA-016, DATA-017 and REV-030."""
import zipfile

import pytest

from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, SecurityError, ValidationError, VerificationError
from sansqrit.sources_a43 import confirm, document_text, extract_fields, read_delta, read_iceberg, read_kuzu


def test_delta_version_is_pinned_and_reproducible(tmp_path):
    deltalake = pytest.importorskip("deltalake")
    pa = pytest.importorskip("pyarrow")
    path = str(tmp_path / "t")
    deltalake.write_deltalake(path, pa.table({"id": [1, 2], "v": [1.5, 2.5]}))
    first = read_delta(path)
    deltalake.write_deltalake(path, pa.table({"id": [3], "v": [9.0]}), mode="append")
    again = read_delta(path, version=first["version"])
    assert first["version"] == 0 and again["checksum"] == first["checksum"] and len(again["rows"]) == 2
    latest = read_delta(path)
    assert latest["version"] == 1 and latest["checksum"] != first["checksum"] and len(latest["rows"]) == 3
    assert read_delta(path, columns=["id"])["schema"] == {"id": "int64"}
    for bad in ({"version": 7}, {"version": -1}, {"columns": ["zz"]}):
        with pytest.raises(ValidationError):
            read_delta(path, **bad)
    with pytest.raises(ResourceLimitExceeded):
        read_delta(path, max_rows=2)
    with pytest.raises(ValidationError):
        read_delta(tmp_path / "none")


def test_iceberg_snapshot_is_pinned_and_reproducible(tmp_path):
    pytest.importorskip("pyiceberg")
    pytest.importorskip("sqlalchemy")
    pa = pytest.importorskip("pyarrow")
    from pyiceberg.catalog.sql import SqlCatalog
    catalog = SqlCatalog("c", uri=f"sqlite:///{(tmp_path / 'c.db').as_posix()}", warehouse="file://" + tmp_path.as_posix())  # pyarrow on Windows wants file://C:/..., Linux gives file:///
    catalog.create_namespace("n")
    data = pa.table({"id": [1, 2]})
    table = catalog.create_table("n.t", schema=data.schema)
    with pytest.raises(ValidationError, match="no snapshot"):
        read_iceberg(catalog, "n.t")
    table.append(data)
    first = read_iceberg(catalog, "n.t")
    catalog.load_table("n.t").append(pa.table({"id": [3]}))
    again = read_iceberg(catalog, "n.t", snapshot_id=first["version"])
    assert again["checksum"] == first["checksum"] and len(read_iceberg(catalog, "n.t")["rows"]) == 3
    with pytest.raises(ValidationError):
        read_iceberg(catalog, "n.t", snapshot_id=1)
    catalog.engine.dispose()


def test_graph_database_keeps_node_keys_and_weights(tmp_path):
    kuzu = pytest.importorskip("kuzu")
    path = str(tmp_path / "g.kuzu")
    db = kuzu.Database(path)
    con = kuzu.Connection(db)
    con.execute("CREATE NODE TABLE Site(id STRING, PRIMARY KEY(id))")
    con.execute("CREATE REL TABLE Road(FROM Site TO Site, km DOUBLE)")
    for k in ("b", "a", "é"):
        con.execute("CREATE (:Site {id: $k})", {"k": k})
    for a, b, w in (("a", "b", 2.5), ("b", "é", -1.0), ("a", "é", 0.1)):
        con.execute("MATCH (x:Site {id: $a}), (y:Site {id: $b}) CREATE (x)-[:Road {km: $w}]->(y)", {"a": a, "b": b, "w": w})
    con.close()
    db.close()
    g = read_kuzu(path, nodes="Site", edges="Road", weight="km")
    assert g["nodes"] == ["a", "b", "é"] and g["edges"] == [("a", "b", 2.5), ("a", "é", 0.1), ("b", "é", -1.0)]
    assert g["indexed_edges"][0] == (0, 1, 2.5)
    assert read_kuzu(path, nodes="Site", edges="Road")["edges"][0][2] == 1.0
    for bad in ({"nodes": "Site) DELETE n //"}, {"nodes": "Nothing"}, {"weight": "zz"}):
        with pytest.raises(ValidationError):
            read_kuzu(path, **{"nodes": "Site", "edges": "Road", **bad})
    with pytest.raises(ResourceLimitExceeded):
        read_kuzu(path, nodes="Site", edges="Road", max_edges=2)
    with pytest.raises(ValidationError):
        read_kuzu(tmp_path / "missing" / "g", nodes="Site", edges="Road")


TEXT = """Invoice
Supplier: Acme Ltd.
Total = 1,200
Due date: 2026-03-31
Paid: 03/04/2026
Weight: 12.5 kg
Count: 4
count: 5
Price: 1.234,50
"""


def test_extraction_flags_every_doubt_and_needs_confirmation(tmp_path):
    schema = {"supplier": "text", "total": "number", "due": "date", "paid": "date", "weight": "number", "count": "number", "price": "number", "vat": "number"}
    out = extract_fields(TEXT, schema, aliases={"due": ["Due date"]})
    f = out["fields"]
    assert f["supplier"]["proposed"] == "Acme Ltd" and f["due"]["proposed"] == "2026-03-31" and f["price"]["proposed"] == 1234.5
    assert set(out["uncertain"]) == {"total", "paid", "weight", "count", "vat"} and all(f[n]["proposed"] is None for n in out["uncertain"])
    assert "thousands or decimals" in f["total"]["doubts"][0] and f["vat"]["doubts"] == ["not found"] and len(f["count"]["candidates"]) == 2
    values = {"supplier": "Acme Ltd", "total": 1200.0, "due": "2026-03-31", "paid": "2026-04-03", "weight": 12.5, "count": 5, "price": 1234.5, "vat": None}
    done = confirm(out, values)
    assert done["row"] == values and "count" in done["changed_from_proposal"] and "supplier" not in done["changed_from_proposal"]
    with pytest.raises(VerificationError):
        confirm(out, {"supplier": "Acme Ltd"})
    for name, value in (("total", "1200"), ("paid", "03/04/2026"), ("count", float("nan"))):
        with pytest.raises(ValidationError):
            confirm(out, {**values, name: value})
    with pytest.raises(ValidationError):
        extract_fields(TEXT, {"a": "money"})
    with pytest.raises(ResourceLimitExceeded):
        extract_fields(TEXT, {"a": "text"}, max_characters=3)


def test_documents_are_read_as_text(tmp_path):
    (tmp_path / "a.html").write_text("<html><style>x:1</style><table><tr><td>Total</td><td>7</td></tr></table><p>Name: Zed</p>", encoding="utf-8")
    out = extract_fields(document_text(tmp_path / "a.html"), {"total": "number", "name": "text"})
    assert out["fields"]["total"]["proposed"] == 7 and out["fields"]["name"]["proposed"] == "Zed"
    ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    with zipfile.ZipFile(tmp_path / "a.docx", "w") as z:
        z.writestr("word/document.xml", f'<w:document xmlns:w="{ns}"><w:body><w:p><w:r><w:t>Total: </w:t></w:r><w:r><w:t>9</w:t></w:r></w:p></w:body></w:document>')
    assert extract_fields(document_text(tmp_path / "a.docx"), {"total": "number"})["fields"]["total"]["proposed"] == 9
    with zipfile.ZipFile(tmp_path / "b.docx", "w") as z:
        z.writestr("word/document.xml", '<!DOCTYPE x [<!ENTITY a "b">]><x>&a;</x>')
    (tmp_path / "c.docx").write_bytes(b"no zip")
    for name in ("b.docx", "c.docx"):
        with pytest.raises(ValidationError):
            document_text(tmp_path / name)
    (tmp_path / "d.pdf").write_bytes(b"%PDF")
    with pytest.raises(FeatureNotAvailableError):
        document_text(tmp_path / "d.pdf")
    with pytest.raises(ResourceLimitExceeded):
        document_text(tmp_path / "a.html", max_bytes=3)


# ---------------------------------------------------------------- signed packages
def rewrite(source, target, change):
    with zipfile.ZipFile(source) as z:
        entries = {n: z.read(n) for n in z.namelist()}
    change(entries)
    with zipfile.ZipFile(target, "w") as z:
        for n, data in entries.items():
            z.writestr(n, data)


def test_signed_packages_reject_everything_else(tmp_path):
    pytest.importorskip("cryptography")
    from sansqrit import market_a43 as market
    private, public = market.new_key()
    other_private, other_public = market.new_key()
    source = tmp_path / "src"
    (source / "sub").mkdir(parents=True)
    (source / "f.py").write_text("raise SystemExit('never run')\n")
    (source / "sub" / "data.txt").write_text("x")
    package = tmp_path / "p.sqpkg"
    market.build_package(source, package, name="acme.tools", version="1.0", private_key=private)
    trusted = {"acme": public}
    assert market.verify_package(package, trusted) == {"name": "acme.tools", "version": "1.0", "signer": "acme", "files": ["f.py", "sub/data.txt"]}
    changes = {"changed": lambda e: e.update({"f.py": b"print(1)"}), "extra": lambda e: e.update({"g.py": b""}),
               "missing": lambda e: e.pop("f.py"), "unsigned": lambda e: e.pop("sqpkg.sig"), "no manifest": lambda e: e.pop("sqpkg.json"),
               "manifest": lambda e: e.update({"sqpkg.json": e["sqpkg.json"].replace(b'"1.0"', b'"2.0"')}),
               "signature": lambda e: e.update({"sqpkg.sig": bytes(64)}), "traversal": lambda e: e.update({"../evil": b"x"})}
    for label, change in changes.items():
        bad = tmp_path / "bad.sqpkg"
        rewrite(package, bad, change)
        with pytest.raises(SecurityError):
            market.verify_package(bad, trusted)
    with pytest.raises(SecurityError, match="trusted"):
        market.verify_package(package, {"x": other_public})
    (tmp_path / "junk.sqpkg").write_bytes(b"junk")
    with pytest.raises(SecurityError):
        market.verify_package(tmp_path / "junk.sqpkg", trusted)
    with pytest.raises(ValidationError):
        market.verify_package(package, {})

    index, target = tmp_path / "index", tmp_path / "installed"
    market.publish(package, index, trusted=trusted)
    with pytest.raises(ValidationError, match="already"):
        market.publish(package, index, trusted=trusted)
    market.build_package(source, tmp_path / "q.sqpkg", name="acme.tools", version="2.0", private_key=other_private)
    with pytest.raises(SecurityError, match="another signer"):
        market.publish(tmp_path / "q.sqpkg", index, trusted={**trusted, "mallory": other_public})
    done = market.install(index, "acme.tools", "1.0", target, trusted=trusted)
    assert (target / "acme.tools-1.0" / "sub" / "data.txt").read_text() == "x" and done["signer"] == "acme"
    with pytest.raises(ValidationError, match="already"):
        market.install(index, "acme.tools", "1.0", target, trusted=trusted)
    (index / "acme.tools" / "3.0.sqpkg").write_bytes(package.read_bytes())
    with pytest.raises(SecurityError, match="another one"):
        market.install(index, "acme.tools", "3.0", target, trusted=trusted)
    for name, version in (("../x", "1"), ("acme", "latest")):
        with pytest.raises(ValidationError):
            market.install(index, name, version, target, trusted=trusted)
    with pytest.raises(ValidationError):
        market.build_package(source, package, name="Bad Name", version="1", private_key=private)
    (source / "a b.txt").write_text("x")
    with pytest.raises(ValidationError, match="unsafe"):
        market.build_package(source, package, name="acme.tools", version="1.0", private_key=private)
