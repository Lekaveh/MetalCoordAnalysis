"""Step 3: residues 404 and 404C are different residues in get_ligands()."""

import gemmi
import pytest

from metalCoord.analysis.structures import (
    CifAtom,
    MetalBond,
    cif_names_from_one_residue,
    get_ligands,
    same_residue,
)
from metalCoord.config import Config
from synthetic_models import atom, residue


@pytest.fixture(autouse=True)
def config_state():
    config = Config()
    saved = (config.distance_threshold, config.simple, config.max_coordination_number)
    config.distance_threshold = 0.5
    config.max_coordination_number = None
    yield config
    (
        config.distance_threshold,
        config.simple,
        config.max_coordination_number,
    ) = saved


def _structure(tmp_path, residues):
    st = gemmi.Structure()
    st.name = "TEST"
    st.cell = gemmi.UnitCell(60, 60, 60, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    for item in residues:
        chain.add_residue(item)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    path = tmp_path / "model.cif"
    st.make_mmcif_document().write_file(str(path))
    st = gemmi.read_structure(str(path))
    st.ncs = []
    st.setup_cell_images()
    return st


def _far_model(tmp_path):
    """LIG 404 and LIG 404C, Zn 6 A apart, each O1 2.0 A from its own Zn."""
    return _structure(
        tmp_path,
        [
            residue("LIG", "404", [atom("ZN", "Zn", (30, 30, 30)), atom("O1", "O", (28, 30, 30))]),
            residue("LIG", gemmi.SeqId(404, "C"), [atom("ZN", "Zn", (36, 30, 30)), atom("O1", "O", (38, 30, 30))]),
        ],
    )


def _bridge_model(tmp_path):
    """The O1 of 404C is 2.0 A from both Zn; the O1 of 404 only from its own Zn."""
    return _structure(
        tmp_path,
        [
            residue("LIG", "404", [atom("ZN", "Zn", (30, 30, 30)), atom("O1", "O", (32, 30, 30))]),
            residue("LIG", gemmi.SeqId(404, "C"), [atom("ZN", "Zn", (30, 34, 30)), atom("O1", "O", (30, 32, 30))]),
        ],
    )


def _residue_code(a):
    return f"{a.residue.seqid.num}{a.residue.seqid.icode.strip()}"


def _sites(structures):
    return {_residue_code(s.metal): s for s in structures}


def _donors(atoms):
    return sorted(f"{_residue_code(a)}/{a.atom.name}" for a in atoms)


@pytest.mark.parametrize("simple", [False, True])
def test_cif_bonds_give_each_site_only_its_own_donor(tmp_path, config_state, simple):
    config_state.simple = simple
    structures, _ = get_ligands(_far_model(tmp_path), "LIG", bonds={"ZN": ["O1"]})

    sites = _sites(structures)
    assert sorted(sites) == ["404", "404C"]
    assert _donors(sites["404"].ligands) == ["404/O1"]
    assert _donors(sites["404C"].ligands) == ["404C/O1"]


@pytest.mark.parametrize("simple", [False, True])
def test_without_cif_bonds_the_other_residue_is_an_extra_ligand(
    tmp_path, config_state, simple
):
    config_state.simple = simple
    structures, _ = get_ligands(_bridge_model(tmp_path), "LIG")

    sites = _sites(structures)
    assert _donors(sites["404"].ligands) == ["404/O1"]
    assert _donors(sites["404"].extra_ligands) == ["404C/O1"]
    assert _donors(sites["404C"].ligands) == ["404C/O1"]
    assert _donors(sites["404C"].extra_ligands) == []


def test_cif_bonds_keep_the_other_residue_as_a_neighbour(tmp_path):
    structures, _ = get_ligands(_bridge_model(tmp_path), "LIG", bonds={"ZN": ["O1"]})

    sites = _sites(structures)
    assert _donors(sites["404"].ligands) == ["404/O1"]
    assert _donors(sites["404"].extra_ligands) == ["404C/O1"]


def test_metals_of_404_and_404c_are_two_locants(tmp_path):
    st = _structure(
        tmp_path,
        [
            residue("LIG", "404", [atom("ZN1", "Zn", (30, 30, 30))]),
            residue("LIG", gemmi.SeqId(404, "C"), [atom("ZN2", "Zn", (32.6, 30, 30))]),
        ],
    )
    structures, registry = get_ligands(
        st, "LIG", metal_metal_bonds={"ZN1": ["ZN2"], "ZN2": ["ZN1"]}
    )

    metals = [s.metal for s in structures]
    assert len(metals) == 2
    assert not metals[0].is_same_locant(metals[1])
    assert not MetalBond(metals[0], metals[1]).is_same_locant()
    assert len(registry) == 0


def _cif_atom(name, seqid, altloc=""):
    res = gemmi.Residue()
    res.name = "LIG"
    res.seqid = gemmi.SeqId(int(seqid[:3]), seqid[3:] or " ")
    return CifAtom(atom(name, "O", (0, 0, 0), altloc=altloc), res, gemmi.Chain("A"))


def test_same_residue_compares_the_insertion_code():
    assert same_residue(_cif_atom("O1", "404"), _cif_atom("O2", "404"))
    assert not same_residue(_cif_atom("O1", "404"), _cif_atom("O1", "404C"))
    assert same_residue(_cif_atom("O1", "404C"), _cif_atom("O1", "404C"))


def test_cif_check_rejects_one_name_from_two_residues():
    assert not cif_names_from_one_residue(
        [_cif_atom("O1", "404"), _cif_atom("O1", "404C")]
    )


def test_cif_check_allows_altloc_copies_of_one_atom():
    assert cif_names_from_one_residue(
        [_cif_atom("O1", "404", "A"), _cif_atom("O1", "404", "B"), _cif_atom("O2", "404")]
    )
