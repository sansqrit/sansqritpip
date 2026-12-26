"""Alpha 47: version and top-level names."""
import sansqrit as sq


def test_version_and_names():
    assert sq.__version__ == "2.0.0a47"
    for name in ('ExactDDManager', 'DeferredProduct'):
        assert callable(getattr(sq, name))
