"""End-to-end check of grouped (centroid) classification on a real structure.

8TNV contains two CUO residues: a Cu2O2 core with a side-on peroxide, so
each copper is bonded to both peroxide oxygens, which are bonded to each
other (a metal-O-O triangle). The grouped view must collapse O1/O2 into a
single centroid while the direct classification remains the best class.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

MODEL = Path(__file__).resolve().parent.parent / "data" / "models" / "8tnv.cif"
PEROXIDE = {"O1", "O2"}


@pytest.fixture(scope="module")
def cuo_sites(tmp_path_factory):
    out = tmp_path_factory.mktemp("grouped") / "CUO.json"
    cmd = [
        sys.executable, "-m", "metalCoord.run",
        "stats", "-l", "CUO", "-p", str(MODEL), "-o", str(out),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    return json.loads(out.read_text())


def _grouped(site):
    return [lig for lig in site["ligands"] if lig["count"] == -1]


def _names(entries, *keys):
    names = set()
    for entry in entries:
        for key in keys:
            names.add(entry[key]["name"])
    return names


def test_every_copper_has_grouped_view(cuo_sites):
    assert len(cuo_sites) == 4
    for site in cuo_sites:
        assert _grouped(site), f"{site['metal']} {site['chain']}: no grouped entry"


def test_direct_class_stays_best(cuo_sites):
    for site in cuo_sites:
        best = site["ligands"][0]
        assert best["count"] != -1
        assert best["coordination"] == 5


def test_peroxide_collapsed_to_single_centroid(cuo_sites):
    for site in cuo_sites:
        for lig in _grouped(site):
            assert lig["description"] == "Grouped fallback (1 groups collapsed)"
            assert len(lig["grouped_base"]) == 1
            centroid = lig["grouped_base"][0]["ligand"]
            assert centroid["kind"] == "centroid"
            assert centroid["n"] == 2
            assert {m["name"] for m in centroid["members"]} == PEROXIDE
            assert {m["residue"] for m in centroid["members"]} == {"CUO"}
            # Side-on Cu-O2 centroid sits roughly 1.8-1.9 A from the metal.
            assert 1.5 < lig["grouped_base"][0]["distance"] < 2.3


def test_collapsed_atoms_absent_from_standard_surfaces(cuo_sites):
    for site in cuo_sites:
        for lig in _grouped(site):
            assert lig["base"] == []
            assert _names(lig["pdb"], "ligand") == {"NE2"}
            assert len(lig["pdb"]) == 3
            assert not _names(lig["angles"], "ligand1", "ligand2") & PEROXIDE


def test_centroid_angles_and_q_rendering(cuo_sites):
    for site in cuo_sites:
        for lig in _grouped(site):
            # One centroid with three histidines -> three Q-N angles.
            assert len(lig["grouped_angles"]) == 3
            for angle in lig["grouped_angles"]:
                kinds = {angle["ligand1"].get("kind"), angle["ligand2"].get("kind")}
                assert "centroid" in kinds
            assert lig["descriptor"].count("Q") == 1
            assert sum(1 for o in lig["order"] if o.get("kind") == "centroid") == 1


def test_tetrahedral_grouped_class_found(cuo_sites):
    for site in cuo_sites:
        classes = {lig["class"] for lig in _grouped(site)}
        assert "tetrahedral" in classes
