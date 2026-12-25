"""A44: verified closures. Tests are in tests/test_a44_*.py."""
CHANGES = {
    "V2-184": ("available", ["sansqrit.editor_a44.check_source", "sansqrit.editor_a44.find_definition", "sansqrit.editor_a44.install_extension"],
               "VS Code extension marks bad qubit indexes and unbound names in .sq files and goes to definitions, tested in VS Code. Static, one file; unknown run-time values are not checked. Not on the Marketplace."),
}
