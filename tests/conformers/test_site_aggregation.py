import ast
import pathlib

import gemmi
import numpy as np
import pytest

from metalCoord.analysis.classify import find_classes_pdb
from metalCoord.analysis.conformers import site_rank
from metalCoord.config import Config

# Tetrahedral directions scaled to a 2.05 A Mg-O distance.
TETRAHEDRON = 2.05 / np.sqrt(3) * np.array(
    [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
)


@pytest.fixture(autouse=True)
def default_distance_threshold():
    config = Config()
    saved = config.distance_threshold
    config.distance_threshold = 0.2
    yield
    config.distance_threshold = saved


def _atom(name, element, xyz, altloc="", occ=1.0):
    atom = gemmi.Atom()
    atom.name = name
    atom.element = gemmi.Element(element)
    atom.pos = gemmi.Position(*xyz)
    atom.occ = occ
    atom.b_iso = 10
    atom.altloc = altloc if altloc else "\x00"
    return atom


def _residue(name, seqid, atoms, het=True):
    residue = gemmi.Residue()
    residue.name = name
    residue.seqid = seqid if isinstance(seqid, gemmi.SeqId) else gemmi.SeqId(seqid)
    residue.het_flag = "H" if het else "A"
    for atom in atoms:
        residue.add_atom(atom)
    return residue


def _waters(chain, center, first_seq):
    for i, offset in enumerate(TETRAHEDRON):
        xyz = np.asarray(center) + offset
        chain.add_residue(_residue("HOH", str(first_seq + i), [_atom("O", "O", xyz)]))


def _write_model(tmp_path, metal_residues, water_centers):
    st = gemmi.Structure()
    st.name = "TEST"
    st.cell = gemmi.UnitCell(60, 60, 60, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    for residue in metal_residues:
        chain.add_residue(residue)
    for i, center in enumerate(water_centers):
        _waters(chain, center, 1000 + 10 * i)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    path = tmp_path / "model.cif"
    st.make_mmcif_document().write_file(str(path))
    return str(path)


def _p2_model(tmp_path):
    """MG A (occupancy 0.6) and MG B (0.4), 0.3 A apart, in one residue."""
    center = np.array([30.0, 30.0, 30.0])
    magnesium = _residue(
        "MG",
        "401",
        [
            _atom("MG", "Mg", center + [-0.15, 0, 0], altloc="A", occ=0.6),
            _atom("MG", "Mg", center + [0.15, 0, 0], altloc="B", occ=0.4),
        ],
    )
    return _write_model(tmp_path, [magnesium], [center])


def test_altloc_copies_of_one_metal_give_two_json_sites(tmp_path):
    pdb_stats, _ = find_classes_pdb("MG", _p2_model(tmp_path))

    sites = pdb_stats.json()
    assert sorted(site["altloc"] for site in sites) == ["A", "B"]
    assert all(site["metal"] == "MG" and site["sequence"] == 401 for site in sites)
    assert pdb_stats.len() == 2


def test_metal_names_are_distinct_strings(tmp_path):
    pdb_stats, _ = find_classes_pdb("MG", _p2_model(tmp_path))

    (monomer,) = list(pdb_stats.monomers())
    assert monomer.metal_names() == ["MG"]
    assert pdb_stats.metal_names() == ["MG"]


def test_name_based_helpers_return_the_heavier_conformer(tmp_path):
    pdb_stats, _ = find_classes_pdb("MG", _p2_model(tmp_path))

    (monomer,) = list(pdb_stats.monomers())
    best = monomer.get_metal("MG")
    assert best.altloc == "A"
    assert best.conformer_weight == pytest.approx(0.6)
    assert best.conformers == ()
    assert best.site_key == ("MG", "A")
    assert monomer.contains("MG")
    assert not monomer.contains("CU")
    assert monomer.get_metal("CU") is None
    assert monomer.get_best_class("MG") is best.get_best_class()


def test_insertion_codes_give_separate_monomers(tmp_path):
    first = np.array([20.0, 20.0, 20.0])
    second = np.array([40.0, 40.0, 40.0])
    residues = [
        _residue("MG", "404", [_atom("MG", "Mg", first)]),
        _residue("MG", gemmi.SeqId(404, "C"), [_atom("MG", "Mg", second)]),
    ]
    pdb_stats, _ = find_classes_pdb(
        "MG", _write_model(tmp_path, residues, [first, second])
    )

    monomers = list(pdb_stats.monomers())
    assert len(monomers) == 2
    sites = pdb_stats.json()
    assert sorted(site["icode"] for site in sites) == [".", "C"]
    assert all(site["sequence"] == 404 for site in sites)


def test_site_rank_prefers_weight_then_occupancy_then_b():
    assert site_rank(0.7, 0.9, 20) < site_rank(0.3, 1.0, 10)
    assert site_rank(0.5, 1.0, 20) < site_rank(0.5, 0.9, 10)
    assert site_rank(0.5, 1.0, 10) < site_rank(0.5, 1.0, 20)
    assert site_rank(0.5, 1.0, 10, ("A",)) < site_rank(0.5, 1.0, 10, ("B",))


def test_conformers_module_has_no_analysis_imports():
    import metalCoord.analysis.conformers as conformers

    tree = ast.parse(pathlib.Path(conformers.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        assert not any(name.startswith("metalCoord") for name in names)
