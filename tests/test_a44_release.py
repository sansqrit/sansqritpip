"""Alpha 44: version, closed row and top-level names."""
import sansqrit as sq
from sansqrit import catalog
from sansqrit.catalog.status_a44 import CHANGES


def test_version_and_rows():
    rows = {r["id"]: r for r in catalog.rows()}
    assert sq.__version__ == "2.0.0a44" and len(CHANGES) == 1
    assert all(rows[k]["status"] == v[0] and rows[k]["apis"] == v[1] and rows[k]["note"] == v[2] and len(v[2]) <= 240 for k, v in CHANGES.items())
    assert callable(sq.check_source) and callable(sq.find_definition) and callable(sq.install_extension)
