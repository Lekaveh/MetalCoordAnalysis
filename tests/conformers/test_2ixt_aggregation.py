"""2IXT: altloc copies of one Ca (A/CA1312, B/CA1313) must both reach the stats."""

import os

import pytest

from metalCoord.analysis.classify import find_classes_from_structures, get_structures
from metalCoord.config import Config

MODEL = os.path.join(
    os.path.dirname(__file__), "..", "data", "models", "2ixt.cif.gz"
)


@pytest.fixture
def cli_distance_threshold():
    config = Config()
    saved = config.distance_threshold
    config.distance_threshold = 0.5
    yield
    config.distance_threshold = saved


def _trimmed(structure, coordination=4):
    """Drops the farthest donors so classification stays fast; identity is kept."""
    extra = structure.coordination() - coordination
    if extra <= 0:
        return structure
    return structure.clean_the_farthest(free=True, n=extra)


def test_2ixt_stats_keep_both_altloc_copies(cli_distance_threshold):
    structures, _ = get_structures("CA", MODEL)
    assert len(structures) == 12

    pdb_stats = find_classes_from_structures([_trimmed(s) for s in structures], {})

    sites = pdb_stats.json()
    assert len(sites) == 12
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
