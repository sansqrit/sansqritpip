"""Alpha 46: version and top-level names."""
import sansqrit as sq


def test_version_and_names():
    for name in ('Pilot', 'Revocations', 'model_card', 'split_manifest', 'WasmHost', 'sign_plugin'):
        assert callable(getattr(sq, name))
