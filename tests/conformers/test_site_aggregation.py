import ast
import pathlib

import gemmi
import numpy as np
import pytest

from metalCoord.analysis.classify import find_classes_pdb
from metalCoord.analysis.conformers import site_rank
from metalCoord.config import Config
from synthetic_models import atom as _atom
from synthetic_models import residue as _residue
from synthetic_models import two_altloc_model as _p2_model
from synthetic_models import write_model as _write_model


@pytest.fixture(autouse=True)
def default_distance_threshold():
    config = Config()
    saved = config.distance_threshold
    config.distance_threshold = 0.2
    yield
    config.distance_threshold = saved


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
    assert best.conformers == ("A",)
    assert best.site_key == ("MG", "A", ("A",))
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
