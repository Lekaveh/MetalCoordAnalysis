"""Step 5 on deposited structures: the sites that get_ligands() builds with the split."""

import os

import pytest

from metalCoord.analysis.classify import get_structures
from metalCoord.analysis.conformers import metal_position
from metalCoord.config import Config
from metalCoord.logging import Logger

MODELS = os.path.join(os.path.dirname(__file__), "..", "data", "models")


@pytest.fixture(autouse=True)
def config(monkeypatch):
    result = Config()
    monkeypatch.setattr(result, "distance_threshold", 0.5)
    monkeypatch.setattr(result, "conformers", "auto")
    monkeypatch.setattr(result, "simple", False)
    monkeypatch.setattr(result, "max_coordination_number", None)
    return result


def _structures(entry, ligand):
    return get_structures(ligand, os.path.join(MODELS, f"{entry}.cif.gz"))[0]


def _site_donors(entry, ligand, chain, sequence):
    """{conformers: donors} of one metal position; a donor is 'ASP287 OD1.A'."""
    return {
        "".join(s.conformers): _donors(s)
        for s in _structures(entry, ligand)
        if (s.chain.name, s.residue.seqid.num) == (chain, sequence)
    }


def _donors(site):
    names = []
    for a in site.all_ligands:
        altloc = a.atom.altloc.replace("\x00", "")
        name = f"{a.residue.name}{a.residue.seqid.num} {a.atom.name}"
        names.append(f"{name}.{altloc}" if altloc else name)
    return sorted(names)


def test_2ixt_both_copies_were_donors():
    blank = ["ALA295 O", "ASP299 OD1", "GLY297 O", "HOH2499 O"]
    assert _site_donors("2ixt", "CA", "B", 1311) == {
        letter: sorted(blank + [f"ASP287 OD1.{letter}", f"ILE288 O.{letter}"])
        for letter in "AB"
    }


def test_1jk3_conformers_have_no_carbon_donors():
    blank = ["ASP170 OD1", "HIS168 NE2", "HIS196 ND1"]
    assert _site_donors("1jk3", "ZN", "A", 401) == {
        letter: sorted(blank + [f"HIS183 NE2.{letter}"]) for letter in "AB"
    }


def test_7qta_states_differ_by_residue():
    blank = ["ASP139 OD2", "ASP65 OD1", "HIS135 NE2", "HIS80 ND1"]
    assert _site_donors("7qta", "ZN", "A", 402) == {
        "A": blank + ["PO4406 O4.A"],
        "B": blank + ["PO4406 O4.B"],
        "C": blank + ["HOH670 O.C"],
    }


def test_6x7y_alternative_sugars():
    blank = ["ASP110 OD1", "ASP111 OD2", "ASP155 OD1", "ASP159 O", "GLY157 O"]
    assert _site_donors("6x7y", "CA", "A", 203) == {
        "A": blank + ["NDG201 O3.A", "NDG201 O4.A"],
        "B": blank + ["NAG202 O3.B", "NAG202 O4.B"],
    }


def test_7rm7_moved_copy():
    blank = ["ASP138 OD1", "HOH544 O", "HOH561 O", "HOH661 O"]
    assert _site_donors("7rm7", "MG", "A", 307) == {
        "A": blank,
        "B": sorted(blank + ["GLN141 OE1.B"]),
    }


def _position(structures, chain, sequence):
    return [
        s
        for s in structures
        if (s.chain.name, s.residue.seqid.num) == (chain, sequence)
    ]


@pytest.mark.parametrize("mode", ["off", "auto"])
def test_5ne5_inconsistent_labels_keep_the_mixed_site(config, mode):
    config.conformers = mode
    (site,) = _position(_structures("5ne5", "CA"), "A", 503)

    assert site.conformers == ()
    assert site.conformer_flags == ("inconsistent-letters",)
    waters = [f"HOH{number} O" for number in (602, 611, 626, 698, 761)]
    assert _donors(site) == ["GLU253 OE2.A", "GLU253 OE2.B", *waters, "TYR313 CE1.C"]


def test_6z8m_identical_conformers_collapse():
    sites = [
        s
        for s in _position(_structures("6z8m", "FCO"), "B", 501)
        if s.metal.name == "FE"
    ]
    blank = ["CYS492 SG", "CYS78 SG", "FCO501 C1", "FCO501 C2", "FCO501 C3"]
    assert {s.conformers: _donors(s) for s in sites} == {
        ("A", "C"): blank,
        ("B",): sorted(blank + ["H2S504 S.B"]),
    }


DUP = [f"DUP904 {name}" for name in ("N3A", "O1G", "O2B", "O3B", "O3G", "PB", "PG")]

# Recorded before `off` started to split the sites.
DONORS_3UIQ = {
    905: ["ASP411 OD1", "ASP411 OD2", "ASP623 OD1", *DUP, "LEU412 O"],
    906: ["ASP684 OD1", "GLU660 OE1", "HOH1156 O"],
    907: ["ASP411 OD2", "ASP623 OD1", "ASP623 OD2", "DUP904 O1G", "DUP904 O2A"]
    + ["HOH1229 O", "HOH1230 O", "HOH1231 O"],
    908: ["ASP411 OD1", "GLU716 OE1", "HOH1038 O"],
    909: ["ASN505 O", "ASN507 OD1", "HOH1132 O", "HOH1346 O", "LYS531 O"],
    910: ["GLU116 OE1", "GLU116 OE2", "HOH1235 O", "HOH1338 O", "HOH1408 O", "HOH1409 O"],
}


@pytest.mark.parametrize("mode", ["off", "auto"])
def test_3uiq_has_nothing_to_split(config, mode):
    config.conformers = mode
    sites = _structures("3uiq", "CA")

    assert all(s.conformers == () and s.conformer_flags == () for s in sites)
    assert [(s.residue.seqid.num, _donors(s)) for s in sites] == list(DONORS_3UIQ.items())


# ---------------------------------------------------------------- one conformer (off)


# (chain, sequence number, metal altloc, conformers, weight, coordination number)
OFF_SITES = {
    ("2ixt", "CA"): [
        ("A", 1312, "A", "A", 0.7, 9),
        ("B", 1311, "", "A", 0.55, 6),
        ("B", 1313, "A", "A", 0.7, 8),
    ],
    ("1jk3", "ZN"): [("A", 401, "", "A", 0.5, 4)],
    ("7qta", "ZN"): [
        (chain, sequence, "", "C", weight, 5)
        for chain in "AB"
        for sequence, weight in ((401, 0.5), (402, 0.5), (403, 0.35))
    ],
    ("6x7y", "CA"): [("A", 203, "", "A", 0.5, 7)],
    ("7rm7", "MG"): [("A", 307, "", "A", 0.57, 4)],
    ("6z8m", "FCO"): [("B", 501, "", "AC", 0.964, 5)],
    ("6z8m", "NI"): [("B", 502, "B", "B", 0.696, 4)],
    ("5ne5", "CA"): [("A", 503, "", "", 0.5, 8)],
    ("3uiq", "CA"): [("A", n, "", "", 1.0, len(d)) for n, d in DONORS_3UIQ.items()],
}


def _record(site):
    return (
        site.chain.name,
        site.residue.seqid.num,
        site.metal.atom.altloc.replace("\x00", ""),
        "".join(site.conformers),
        round(site.conformer_weight, 3),
        site.coordination(),
    )


@pytest.mark.parametrize("entry, ligand", OFF_SITES)
def test_off_writes_one_auto_site_per_position(config, entry, ligand):
    auto = _structures(entry, ligand)
    config.conformers = "off"
    off = _structures(entry, ligand)

    positions = [metal_position(s) for s in off]
    assert len(set(positions)) == len(positions)
    assert set(positions) == {metal_position(s) for s in auto}
    written = [(_record(s), _donors(s)) for s in auto]
    assert all((_record(s), _donors(s)) in written for s in off)

    expected = OFF_SITES[entry, ligand]
    listed = {record[:2] for record in expected}
    assert [r for r in map(_record, off) if r[:2] in listed] == expected


@pytest.mark.parametrize("mode", ["off", "auto"])
@pytest.mark.parametrize(
    "entry, ligand, expected",
    [
        ("7qta", "ZN", ("A", 401, "", "C", 0.5, 5)),
        ("6z8m", "FCO", ("B", 501, "", "AC", 0.964, 5)),
    ],
)
def test_update_takes_the_conformer_of_off(config, entry, ligand, expected, mode):
    config.conformers = mode
    path = os.path.join(MODELS, f"{entry}.cif.gz")
    (site,) = get_structures(ligand, path, only_best=True)[0]

    assert _record(site) == expected


def test_6z8m_warning_does_not_name_the_merged_letter(config, monkeypatch):
    messages = []
    monkeypatch.setattr(Logger, "warning", lambda self, text: messages.append(text))
    config.conformers = "off"
    _structures("6z8m", "FCO")

    (message,) = messages
    assert message.startswith("B - FCO - 501: conformer A+C is used, B left out.")
