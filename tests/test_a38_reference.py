"""The chemistry engine next to PySCF, an independent program. Runs where PySCF is installed (no wheel for Windows)."""
import numpy as np
import pytest

from sansqrit import chemistry_a38 as chem
from sansqrit.chemistry_a38 import Molecule
from sansqrit.correlation_a38 import eom_ccsd
from sansqrit.scf_a38 import atom_slopes

pyscf = pytest.importorskip("pyscf")

MOLECULES = {
    "water": Molecule("OHH", ((0, 0, 0.1), (0, 0.76, -0.48), (0, -0.76, -0.48))),
    "lithium fluoride": Molecule(("Li", "F"), ((0, 0, 0), (0, 0, 1.56))),
    "carbon monoxide": Molecule("CO", ((0, 0, 0), (0, 0, 1.13))),
    "hydroxyl": Molecule("OH", ((0, 0, 0), (0, 0.1, 0.96)), 0, 1),
    "ammonium": Molecule("NHHHH", ((0, 0, 0), (0.6, 0.6, 0.6), (0.6, -0.6, -0.6), (-0.6, 0.6, -0.6), (-0.6, -0.6, 0.6)), 1),
}


def theirs(m, basis):
    from pyscf import gto
    if basis == "cc-pvdz" and "Li" in m.symbols:
        # PySCF holds the lithium set of 2014 (d exponent 0.1239); the Basis Set Exchange now has 0.1144. Both programs get ours.
        from sansqrit.gaussian_a38 import _library
        shells = _library()["sets"]["cc-pVDZ"]["elements"]
        basis = {s: [[l, *map(list, zip(e, c))] for l, e, c in shells[s]] for s in set(m.symbols)}
    return gto.M(atom=[(s, r) for s, r in zip(m.symbols, m.places)], basis=basis, charge=m.charge, spin=m.unpaired, cart=isinstance(basis, str) and basis == "6-31g*", verbose=0)


@pytest.mark.parametrize("name", MOLECULES)
@pytest.mark.parametrize("basis", ["STO-3G", "6-31G*", "cc-pVDZ"])
def test_energies(name, basis):
    from pyscf import cc, mp, scf
    m = MOLECULES[name]
    mol = theirs(m, basis.lower())
    mf = (scf.UHF if m.unpaired else scf.RHF)(mol)
    mf.conv_tol = 1e-11
    e = mf.kernel()
    ours = chem.mean_field(m, basis)
    assert len(ours.basis_functions) == mol.nao
    assert ours.energy == pytest.approx(e, abs=2e-6)
    core = sum(s != "H" for s in m.symbols)
    if len(ours.basis_functions) - core < (m.electrons + 1) // 2 - core + 1:
        return
    assert chem.energy(m, "MP2", basis)["energy"] == pytest.approx(e + mp.MP2(mf, frozen=core).kernel()[0], abs=3e-6)
    if basis == "cc-pVDZ" and m.unpaired:
        return
    run = cc.CCSD(mf, frozen=core)
    run.conv_tol = 1e-9
    run.kernel()
    assert chem.energy(m, "CCSD", basis)["energy"] == pytest.approx(run.e_tot, abs=3e-6)
    assert chem.energy(m, "CCSD(T)", basis)["energy"] == pytest.approx(run.e_tot + run.ccsd_t(), abs=3e-6)


def test_the_largest_basis_set():
    from pyscf import scf
    m = MOLECULES["water"]
    assert chem.energy(m, "HF", "cc-pVTZ")["energy"] == pytest.approx(scf.RHF(theirs(m, "cc-pvtz")).run(conv_tol=1e-11).e_tot, abs=2e-6)


@pytest.mark.parametrize("method, code", [("LDA", "lda,vwn"), ("PBE", "pbe,pbe"), ("PBE0", "pbe0")])
@pytest.mark.parametrize("name", ["water", "hydroxyl"])
def test_density_functionals(method, code, name):
    from pyscf import dft
    m = MOLECULES[name]
    mf = (dft.UKS if m.unpaired else dft.RKS)(theirs(m, "cc-pvdz"))
    mf.xc, mf.grids.level = code, 5
    assert chem.energy(m, method, "cc-pVDZ")["energy"] == pytest.approx(mf.kernel(), abs=3e-4)


def test_exact_energies_slopes_and_excitations():
    from pyscf import cc, fci, scf
    m = MOLECULES["water"]
    mol = theirs(m, "sto-3g")
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    assert chem.energy(m, "FCI", "STO-3G", freeze_core=False)["energy"] == pytest.approx(fci.FCI(mf).kernel()[0], abs=1e-7)
    ours = chem.mean_field(m, "STO-3G", tolerance=1e-9)
    assert np.allclose(atom_slopes(ours), mf.nuc_grad_method().kernel(), atol=2e-6)
    assert np.allclose(chem.mean_field(m, "STO-3G", tolerance=1e-9).dipole, mf.dip_moment(unit="AU", verbose=0), atol=1e-5)
    run = cc.RCCSD(mf).run(conv_tol=1e-10)
    singlets, _ = run.eomee_ccsd_singlet(nroots=2)
    got = eom_ccsd(ours, states=20)
    lines = got["excitation"][np.abs(np.array(got["spin_square"])) < 0.1]
    for e in np.atleast_1d(singlets):
        assert np.min(np.abs(lines - e)) < 1e-5


def test_integrals_written_for_other_programs(tmp_path):
    from pyscf.tools import fcidump

    from sansqrit.correlation_a38 import orbital_integrals
    m = MOLECULES["water"]
    ours = chem.mean_field(m, "6-31G")
    i = orbital_integrals(ours, frozen=1)
    path = tmp_path / "FCIDUMP"
    path.write_text(chem.write_fcidump(i["one"], i["two"], 8, constant=i["constant"]))
    data = fcidump.read(str(path), verbose=False)
    assert data["NORB"] == 12 and data["NELEC"] == 8 and data["ECORE"] == pytest.approx(i["constant"])
    fcidump.from_integrals(str(path), i["one"], i["two"], 12, 8, nuc=i["constant"])
    back = chem.read_fcidump(path.read_text())
    assert np.allclose(back["one"], i["one"], atol=1e-10) and np.allclose(back["two"], i["two"], atol=1e-10)