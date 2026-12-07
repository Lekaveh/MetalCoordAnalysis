"""Step 5 on deposited structures: the sites that get_ligands() builds with the split."""

import os

import pytest

from metalCoord.analysis.classify import get_structures
from metalCoord.config import Config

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


def test_5ne5_inconsistent_labels_keep_the_mixed_site(config):
    (site,) = _position(_structures("5ne5", "CA"), "A", 503)
    config.conformers = "off"
    (today,) = _position(_structures("5ne5", "CA"), "A", 503)

    assert site.conformers == ()
    assert site.conformer_flags == ("inconsistent-letters",)
    assert today.conformer_flags == ()
    assert site.coordination() == 8
    assert _donors(site) == _donors(today)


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


def test_3uiq_has_nothing_to_split(config):
    auto = _structures("3uiq", "CA")
    config.conformers = "off"
    off = _structures("3uiq", "CA")

    assert len(auto) == 6
    assert all(s.conformers == () and s.conformer_flags == () for s in auto)
    assert [_donors(s) for s in auto] == [_donors(s) for s in off]
