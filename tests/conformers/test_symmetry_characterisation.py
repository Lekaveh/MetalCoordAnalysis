"""Step 4 characterisation: today's donors of a metal on a special position.

Zn (occupancy 0.5) sits on the 2-fold axis of P 1 2 1. Water 501 has copies A (0.6)
and B (0.4); water 502 is blank. The symmetry-image deduplication of get_ligands()
keeps an image when its occupancy plus the metal occupancy exceeds 1, and otherwise
drops it when an asymmetric-unit copy of the same atom (any altloc) already accounts for
the metal occupancy. So the image of 501 A is a donor, the image of 501 B is not.

With --conformers auto (step 5) each conformer gets its own site. The deduplication then
compares copies of one letter only: A + A' has the occupancy to be kept, as before, and
the image of 501 B is still dropped, now because of 501 B itself (0.4 + 0.4 > 0.5).
"""

import gemmi
import pytest

from metalCoord.analysis.structures import get_ligands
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


def _special_position_model(tmp_path):
    st = gemmi.Structure()
    st.name = "TEST"
    st.cell = gemmi.UnitCell(30, 30, 30, 90, 90, 90)
    st.spacegroup_hm = "P 1 2 1"
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    chain.add_residue(residue("ZN", "401", [atom("ZN", "Zn", (0, 10, 0), occ=0.5)]))
    chain.add_residue(
        residue(
            "HOH",
            "501",
            [
                atom("O", "O", (1.45, 8.55, 0), altloc="A", occ=0.6),
                atom("O", "O", (0.3, 8.55, 1.42), altloc="B", occ=0.4),
            ],
        )
    )
    chain.add_residue(residue("HOH", "502", [atom("O", "O", (1.45, 11.45, 0))]))
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    path = tmp_path / "special.cif"
    st.make_mmcif_document().write_file(str(path))
    st = gemmi.read_structure(str(path))
    st.ncs = []
    st.setup_cell_images()
    return st


def _donors(site):
    return sorted(
        (
            a.residue.seqid.num,
            a.atom.altloc.replace("\x00", ""),
            a.symmetry,
            round(a.pos.x, 2),
            round(a.pos.z, 2),
        )
        for a in list(site.ligands) + list(site.extra_ligands)
    )


# (sequence number, altloc, symmetry image, x, z) of every donor today.
EXPECTED_DONORS = [
    (501, "A", 0, 1.45, 0.0),
    (501, "A", 1, -1.45, 0.0),
    (501, "B", 0, 0.3, 1.42),
    (502, "", 0, 1.45, 0.0),
    (502, "", 1, -1.45, 0.0),
]


@pytest.mark.parametrize("simple", [False, True])
def test_special_position_donors(tmp_path, config_state, simple):
    config_state.simple = simple
    st = _special_position_model(tmp_path)
    assert len(st.cell.images) == 1

    structures, registry = get_ligands(st, "ZN")

    assert len(structures) == 1
    site = structures[0]
    assert _donors(site) == EXPECTED_DONORS
    assert site.coordination() == 5
    assert site.conformers == ()
    assert site.conformer_weight == pytest.approx(0.5)
    assert len(registry) == 0


@pytest.mark.parametrize("simple", [False, True])
def test_special_position_donors_per_conformer(
    tmp_path, config_state, monkeypatch, simple
):
    config_state.simple = simple
    monkeypatch.setattr(config_state, "conformers", "auto")

    structures, _ = get_ligands(_special_position_model(tmp_path), "ZN")

    assert {s.conformers: _donors(s) for s in structures} == {
        (letter,): [d for d in EXPECTED_DONORS if d[1] in ("", letter)]
        for letter in "AB"
    }
    assert [s.conformer_weight for s in structures] == pytest.approx([0.6, 0.4])
