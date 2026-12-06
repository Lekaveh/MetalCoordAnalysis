"""Small synthetic models for the conformer tests."""

import gemmi
import numpy as np

# Tetrahedral directions scaled to a 2.05 A Mg-O distance.
TETRAHEDRON = 2.05 / np.sqrt(3) * np.array(
    [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
)


def atom(name, element, xyz, altloc="", occ=1.0):
    result = gemmi.Atom()
    result.name = name
    result.element = gemmi.Element(element)
    result.pos = gemmi.Position(*xyz)
    result.occ = occ
    result.b_iso = 10
    result.altloc = altloc if altloc else "\x00"
    return result


def residue(name, seqid, atoms, het=True):
    result = gemmi.Residue()
    result.name = name
    result.seqid = seqid if isinstance(seqid, gemmi.SeqId) else gemmi.SeqId(seqid)
    result.het_flag = "H" if het else "A"
    for item in atoms:
        result.add_atom(item)
    return result


def waters(chain, center, first_seq):
    for i, offset in enumerate(TETRAHEDRON):
        xyz = np.asarray(center) + offset
        chain.add_residue(residue("HOH", str(first_seq + i), [atom("O", "O", xyz)]))


def write_model(tmp_path, metal_residues, water_centers):
    st = gemmi.Structure()
    st.name = "TEST"
    st.cell = gemmi.UnitCell(60, 60, 60, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    for item in metal_residues:
        chain.add_residue(item)
    for i, center in enumerate(water_centers):
        waters(chain, center, 1000 + 10 * i)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    path = tmp_path / "model.cif"
    st.make_mmcif_document().write_file(str(path))
    return str(path)


def two_altloc_model(tmp_path):
    """MG A (occupancy 0.6) and MG B (0.4), 0.3 A apart, in one residue."""
    center = np.array([30.0, 30.0, 30.0])
    magnesium = residue(
        "MG",
        "401",
        [
            atom("MG", "Mg", center + [-0.15, 0, 0], altloc="A", occ=0.6),
            atom("MG", "Mg", center + [0.15, 0, 0], altloc="B", occ=0.4),
        ],
    )
    return write_model(tmp_path, [magnesium], [center])


def blank_model(tmp_path, occ=0.8):
    """One blank-altloc MG with four waters."""
    center = np.array([30.0, 30.0, 30.0])
    magnesium = residue("MG", "401", [atom("MG", "Mg", center, occ=occ)])
    return write_model(tmp_path, [magnesium], [center])
