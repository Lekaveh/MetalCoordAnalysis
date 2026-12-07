"""--save writes the COD structures of every site to its own folder."""

from pathlib import Path

import gemmi
import numpy as np
import pytest

from metalCoord.analysis.classify import find_classes_pdb
from metalCoord.config import Config
from metalCoord.service.analysis import save_cods
from synthetic_models import (
    TETRAHEDRON,
    atom,
    blank_model,
    residue,
    two_altloc_model,
    write_model,
)

CENTER = np.array([30.0, 30.0, 30.0])


@pytest.fixture(autouse=True)
def config(monkeypatch):
    result = Config()
    monkeypatch.setattr(result, "distance_threshold", 0.5)
    monkeypatch.setattr(result, "conformers", "off")
    monkeypatch.setattr(result, "save", True)
    monkeypatch.setattr(result, "use_pdb", True)
    monkeypatch.setattr(result, "max_sample_size", 50)
    return result


def _split_water_model(tmp_path):
    """Blank MG 401 with three blank waters and one water in conformers A and B."""
    donors = CENTER + TETRAHEDRON
    residues = [residue("MG", "401", [atom("MG", "Mg", CENTER)])]
    for i, xyz in enumerate(donors[:3]):
        residues.append(residue("HOH", str(501 + i), [atom("O", "O", xyz)]))
    copies = [
        atom("O", "O", donors[3] + [0.3, 0, 0], altloc="A", occ=0.5),
        atom("O", "O", donors[3] - [0.3, 0, 0], altloc="B", occ=0.5),
    ]
    residues.append(residue("HOH", "601", copies))
    return write_model(tmp_path, residues, [])


def _insertion_code_model(tmp_path):
    """MG 404 and MG 404C, 15 A apart, four waters each."""
    other = CENTER + [15, 0, 0]
    metals = [
        residue("MG", "404", [atom("MG", "Mg", CENTER)]),
        residue("MG", gemmi.SeqId(404, "C"), [atom("MG", "Mg", other)]),
    ]
    return write_model(tmp_path, metals, [CENTER, other])


@pytest.mark.parametrize(
    "model, conformers, folders",
    [
        (blank_model, "off", ["401/MG"]),
        (two_altloc_model, "off", ["401/MG_A"]),
        (two_altloc_model, "auto", ["401/MG_A", "401/MG_B"]),
        (_split_water_model, "auto", ["401/MG_A", "401/MG_B"]),
        (_insertion_code_model, "off", ["404/MG", "404C/MG"]),
    ],
)
def test_every_site_has_its_own_folder(tmp_path, config, model, conformers, folders):
    config.conformers = conformers
    pdb_stats, _ = find_classes_pdb("MG", model(tmp_path))
    ligands = [ligand for metal in pdb_stats.metals for ligand in metal.ligands]
    to_save = sum(len(list(ligand.cods)) for ligand in ligands)
    assert to_save > 0

    save_cods(pdb_stats, str(tmp_path))

    root = tmp_path / "cod" / "MG" / "A"
    files = [path for path in root.rglob("*") if path.is_file()]
    assert len(files) == to_save
    written = {path.parent.relative_to(root) for path in files}
    assert written == {Path(folder, "tetrahedral") for folder in folders}


def test_merged_conformers_are_joined_in_the_folder_name(tmp_path, monkeypatch):
    pdb_stats, _ = find_classes_pdb("MG", blank_model(tmp_path))
    (metal,) = pdb_stats.metals
    monkeypatch.setattr(metal, "_conformers", ("A", "C"))

    save_cods(pdb_stats, str(tmp_path))

    assert (tmp_path / "cod" / "MG" / "A" / "401" / "MG_A+C" / "tetrahedral").is_dir()
