"""Release data of Alpha 28."""
import importlib
import importlib.util

import pytest

import sansqrit as sq
from sansqrit import catalog
from sansqrit.catalog.status_a28 import CHANGES
from sansqrit.errors import FeatureNotAvailableError

OPTIONAL = {"torch_a28": "torch", "jax_a28": "jax", "sklearn_a28": "sklearn"}


def test_version_and_rows():
    rows = {r["id"]: r for r in catalog.rows()}
    assert sq.__version__ == "2.0.0a28" and len(CHANGES) == 67
    assert all(rows[k]["status"] == "available" and rows[k]["apis"] == v[1] and rows[k]["note"] == v[2] for k, v in CHANGES.items())
    assert all(rows[k]["status"] != "available" for k in ("QML-046", "QML-049", "GL-090"))  # GPU, TensorFlow and solver versions are open


def test_every_named_function_exists():
    for _, apis, _ in CHANGES.values():
        for a in apis:
            if a.startswith("tools/"):
                continue
            _, module, *names = a.split(".")
            if module in OPTIONAL and importlib.util.find_spec(OPTIONAL[module]) is None:
                with pytest.raises(FeatureNotAvailableError, match="pip install"):
                    importlib.import_module("sansqrit." + module)
                continue
            x = importlib.import_module("sansqrit." + module)
            for n in names:
                x = getattr(x, n)


def test_new_names_load_from_the_package():
    assert sq.ParameterSweep.__module__ == "sansqrit.learned_a28" and sq.Predictor.__module__ == sq.ModelRegistry.__module__ == "sansqrit.modelops_a28" and sq.compare_models.__module__ == "sansqrit.study_a28"
