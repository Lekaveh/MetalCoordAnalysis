"""Step 2: every site carries its conformer fields (conformers, weight, flags)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from metalCoord.analysis.classify import find_classes_pdb, get_structures
from metalCoord.analysis.conformers import site_key
from metalCoord.config import Config
from synthetic_models import blank_model, two_altloc_model


@pytest.fixture(autouse=True)
def config(monkeypatch):
    monkeypatch.setattr(Config(), "distance_threshold", 0.2)
    monkeypatch.setattr(Config(), "conformers", "auto")


def test_blank_metal_is_not_split(tmp_path):
    pdb_stats, _ = find_classes_pdb("MG", blank_model(tmp_path, occ=0.8))

    (site,) = pdb_stats.json()
    assert site["altloc"] == ""
    assert site["conformers"] == []
    assert site["conformer_weight"] == pytest.approx(0.8)
    assert site["conformer_flags"] == []


def test_metal_with_own_altloc_gets_its_letter(tmp_path):
    pdb_stats, _ = find_classes_pdb("MG", two_altloc_model(tmp_path))

    sites = {site["altloc"]: site for site in pdb_stats.json()}
    assert sites["A"]["conformers"] == ["A"]
    assert sites["B"]["conformers"] == ["B"]
    assert sites["A"]["conformer_weight"] == pytest.approx(0.6)
    assert sites["B"]["conformer_weight"] == pytest.approx(0.4)
    assert sites["A"]["conformer_flags"] == sites["B"]["conformer_flags"] == []
    metal = next(m for m in pdb_stats.metals if m.altloc == "B")
    assert metal.site_key == ("MG", "B", ("B",))


def test_conformer_fields_survive_clean_the_farthest(tmp_path):
    structures, _ = get_structures("MG", two_altloc_model(tmp_path))
    structure = next(s for s in structures if s.metal.atom.altloc == "B")
    structure.conformer_weight = 0.25
    structure.conformer_flags = ["inconsistent-letters"]

    cleaned = structure.clean_the_farthest(free=True, n=1)

    assert cleaned.coordination() == structure.coordination() - 1
    assert cleaned.conformers == ("B",)
    assert cleaned.conformer_weight == pytest.approx(0.25)
    assert cleaned.conformer_flags == ("inconsistent-letters",)


def test_site_key_is_hashable_with_conformers():
    site = {
        "chain": "A",
        "residue": "MG",
        "sequence": 401,
        "icode": ".",
        "altloc": "",
        "metal": "MG",
        "metalElement": "Mg",
        "conformers": ["A", "B"],
    }
    key = site_key(site)

    assert {key: 1}[key] == 1
    assert key[-1] == ("A", "B")
    assert site_key({**site, "conformers": ["A"]}) != key
    assert site_key({k: v for k, v in site.items() if k != "conformers"})[-1] == ()


def test_debug_mode_traces_both_altloc_sites(tmp_path):
    output = tmp_path / "mg.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "metalCoord.run",
            "--no-progress",
            "stats",
            "--debug",
            "--conformers",
            "auto",
            "-l",
            "MG",
            "-p",
            two_altloc_model(tmp_path),
            "-o",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    payload = json.loads(Path(str(output) + ".debug.json").read_text(encoding="utf-8"))
    traced = {
        item["metal_site"]["altloc"]: item["metal_site"]
        for item in payload["trace"]["structures"]
    }
    assert sorted(traced) == ["A", "B"]
    for letter, weight in (("A", 0.6), ("B", 0.4)):
        assert traced[letter]["conformers"] == [letter]
        assert traced[letter]["conformer_weight"] == pytest.approx(weight)
        assert traced[letter]["conformer_flags"] == []

    steps = payload["domain_report"]["steps"]
    detected = next(step for step in steps if "metal_sites" in step.get("key_data", {}))
    sites = detected["key_data"]["metal_sites"]
    assert sorted(site["conformers"][0] for site in sites) == ["A", "B"]

    selected = [
        record["metal_site"]["altloc"]
        for record in payload["descriptor_info"]
        if record["selected"]
    ]
    assert sorted(selected) == ["A", "B"]
