"""2IXT: altloc copies of one Ca (A/CA1312, B/CA1313) must both reach the stats."""

import os

import pytest

from metalCoord.analysis.classify import find_classes_from_structures, get_structures
from metalCoord.config import Config

MODEL = os.path.join(
    os.path.dirname(__file__), "..", "data", "models", "2ixt.cif.gz"
)


@pytest.fixture(autouse=True)
def config(monkeypatch):
    result = Config()
    monkeypatch.setattr(result, "distance_threshold", 0.5)
    monkeypatch.setattr(result, "conformers", "auto")
    return result


def _trimmed(structure, coordination=4):
    """Drops the farthest donors so classification stays fast; identity is kept."""
    extra = structure.coordination() - coordination
    if extra <= 0:
        return structure
    return structure.clean_the_farthest(free=True, n=extra)


def test_2ixt_stats_keep_both_altloc_copies():
    structures, _ = get_structures("CA", MODEL)
    assert len(structures) == 13  # 12 Ca atoms; B/CA1311 has two conformers

    pdb_stats = find_classes_from_structures([_trimmed(s) for s in structures], {})

    sites = pdb_stats.json()
    assert len(sites) == 13
    keys = {(site["chain"], site["sequence"], site["altloc"]) for site in sites}
    for chain, sequence in [("A", 1312), ("B", 1313)]:
        assert (chain, sequence, "A") in keys
        assert (chain, sequence, "B") in keys

    by_code = {monomer.code: monomer for monomer in pdb_stats.monomers()}
    for code in [("A", "CA", 1312), ("B", "CA", 1313)]:
        monomer = by_code[code]
        assert monomer.len() == 2
        assert monomer.metal_names() == ["CA"]
        best = monomer.get_metal("CA")
        assert best.altloc == "A"
        assert best.conformer_weight == pytest.approx(0.7)


def test_2ixt_off_stats_have_one_site_per_position(config):
    config.conformers = "off"
    structures, _ = get_structures("CA", MODEL)

    pdb_stats = find_classes_from_structures([_trimmed(s) for s in structures], {})

    fields = ("chain", "sequence", "altloc", "conformers", "conformer_weight")
    assert sorted(tuple(site[f] for f in fields) for site in pdb_stats.json()) == [
        ("A", 1310, "", [], 1.0),
        ("A", 1311, "", [], 1.0),
        ("A", 1312, "A", ["A"], 0.7),
        ("A", 1313, "", [], 0.7),
        ("A", 1314, "", [], 0.6),
        ("B", 1311, "", ["A"], 0.55),
        ("B", 1312, "", [], 1.0),
        ("B", 1313, "A", ["A"], 0.7),
        ("B", 1314, "", [], 0.7),
        ("B", 1315, "", [], 0.6),
    ]
