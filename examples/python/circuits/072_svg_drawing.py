"""Export a circuit diagram as SVG.
The output is well-formed XML that mentions the gates used.
"""
import xml.etree.ElementTree as ET
from pathlib import Path
from sansqrit import CircuitIR
from sansqrit.compiler_a7 import circuit_svg

c = CircuitIR(3).h(0).cx(0, 1).cx(1, 2).t(2)
svg = circuit_svg(c)
Path("ghz.svg").write_text(svg, encoding="utf-8")
root = ET.parse("ghz.svg").getroot()

assert root.tag.endswith("svg")
labels = " ".join(e.text or "" for e in root.iter())
assert "H" in labels and "T" in labels
print(len(svg), "characters of SVG")
