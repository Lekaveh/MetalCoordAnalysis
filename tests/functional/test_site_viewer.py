from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Iterator

import gemmi
import pytest

from metalCoord.analysis.structures import get_ligands
from metalCoord.cli.commands.batch import _build_update_args, UPDATE_DEFAULTS
from metalCoord.cli.parser import create_parser
from metalCoord.cli.commands.stats import handle_stats
from metalCoord.cli.commands.update import handle_update
from metalCoord.config import Config
from metalCoord.logging import Logger
from metalCoord.service import analysis
from metalCoord.service.site_viewer import build_data
from tutorial.json2html import main

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "tests" / "data" / "models"
TUTORIAL = ROOT / "tutorial"


@pytest.fixture(autouse=True)
def restore_config() -> Iterator[None]:
    """The CLI handlers change the singleton Config."""
    config = Config()
    saved = dict(config.__dict__)
    yield
    config.__dict__.clear()
    config.__dict__.update(saved)


def read_data(page: Path) -> dict[str, Any]:
    embedded = re.search(r'id="data">(.*?)</script>', page.read_text(encoding="utf-8"), re.S)
    assert embedded
    return json.loads(embedded.group(1))  # type: ignore[no-any-return]


def build(json_path: Path, model: str) -> dict[str, Any]:
    return build_data(gemmi.read_structure(str(MODELS / model)), json.loads(json_path.read_text()))


def names(data: dict[str, Any]) -> list[str]:
    return [data["atoms"][s["metal"]][0] for s in data["sites"]]


def distance(data: dict[str, Any], i: int, j: int) -> float:
    return math.dist(data["atoms"][i][4:7], data["atoms"][j][4:7])


def atom_record(name: str, residue: str, sequence: int, **kwargs: Any) -> dict[str, Any]:
    return {"name": name, "element": name[0], "chain": "A", "residue": residue, "sequence": sequence,
            "icode": ".", "altloc": "", "symmetry": 0, **kwargs}  # fmt: skip


def write_site(path: Path, **sections: Any) -> str:
    """JSON with the Al site of 4DL8 with the given sections of its coordination class."""
    site = {"metal": "AL", "chain": "A", "residue": "AF3", "sequence": 302, "icode": ".", "altloc": "",
            "ligands": [{"class": "test", **sections}]}  # fmt: skip
    path.write_text(json.dumps([site]))
    return str(path)


def test_html_is_self_contained(tmp_path: Path) -> None:
    output = tmp_path / "out.html"
    main([str(TUTORIAL / f"4dl8_{m}_mc.json") for m in ("AF3", "MG", "NA")], str(MODELS / "4dl8.cif"), str(output))
    page = output.read_text(encoding="utf-8")
    assert not re.search(r"https?://|<link|src=", page)
    assert "@@" not in page
    data = read_data(output)
    assert names(data) == ["AL", "MG", "MG", "NA"]
    site = data["sites"][0]
    assert len(site["classes"][0]["distances"]) == 6
    for ligand, _, _ in site["classes"][0]["distances"]:
        assert 1.7 < distance(data, site["metal"], ligand) < 2.0


def test_symmetry_copies_agree_with_metalcoord() -> None:
    """Atoms of symmetry copies are at the same distances from the metal as in the MetalCoord analysis."""
    st = gemmi.read_structure(str(MODELS / "3kw8.cif"))
    expected = {}
    for structure in get_ligands(st, "CU")[0]:
        for ligand in structure.all_ligands:
            if ligand.symmetry:
                key = (structure.metal.residue.seqid.num, ligand.residue.seqid.num, ligand.atom.name)
                expected[key] = (math.dist(structure.metal.pos.tolist(), ligand.pos.tolist()), ligand.symmetry_operator)
    data = build(TUTORIAL / "3kw8_CU_mc.json", "3kw8.cif")
    checked = 0
    for site in data["sites"]:
        metal_seq = int(data["residues"][data["atoms"][site["metal"]][2]][2])
        for ligand, _, _ in site["classes"][0]["distances"]:
            _, _, seq, operator = data["residues"][data["atoms"][ligand][2]]
            if operator:
                dist, expected_operator = expected[(metal_seq, int(seq), data["atoms"][ligand][0])]
                assert distance(data, site["metal"], ligand) == pytest.approx(dist, abs=0.005)
                assert gemmi.Op(operator) == gemmi.Op(expected_operator)
                checked += 1
    assert checked


def test_centroid_and_missing_atom(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(Logger, "warning", lambda self, message: warnings.append(message))
    members = [atom_record("F1", "AF3", 302), atom_record("F2", "AF3", 302)]
    path = write_site(
        tmp_path / "site.json",
        pdb=[{"ligand": atom_record("XX", "AF3", 302), "distance": [2.0], "std": [0.1]}],
        grouped_base=[{"ligand": {"name": "Q1", "kind": "centroid", "members": members}, "distance": 1.2, "std": 0.1}],
    )
    data = build(Path(path), "4dl8.cif")
    ((centroid, values, stds),) = data["sites"][0]["classes"][0]["distances"]
    assert [data["atoms"][i][0] for i in centroid["members"]] == ["F1", "F2"]
    assert (values, stds) == ([1.2], [0.1])
    assert "A/AF3 302/XX" in warnings[0]


def test_text_from_json_cannot_close_script(tmp_path: Path) -> None:
    path = write_site(tmp_path / "site.json", description="</script><b>")
    output = tmp_path / "out.html"
    main([path], str(MODELS / "4dl8.cif"), str(output))
    assert "</script><b>" not in output.read_text(encoding="utf-8")


def test_wrong_model(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="No metal site"):
        main([str(TUTORIAL / "4dl8_MG_mc.json")], str(MODELS / "3kw8.cif"), str(tmp_path / "out.html"))


def run(*argv: str) -> None:
    args = create_parser().parse_args(argv)
    {"stats": handle_stats, "update": handle_update}[args.command](args)


def status(output: Path) -> str:
    return str(json.loads(Path(f"{output}.status.json").read_text())["status"])


def test_stats_html(tmp_path: Path) -> None:
    output = tmp_path / "af3.json"
    run("stats", "-l", "AF3", "-p", str(MODELS / "4dl8.cif"), "-o", str(output), "--html")
    assert status(output) == "Success"
    data = read_data(tmp_path / "af3.json.html")
    assert data["title"] == "4dl8"
    assert names(data) == ["AL"]


def test_stats_html_all_ligands(tmp_path: Path) -> None:
    """Without -l, there is one page with the sites of all ligands."""
    output = tmp_path / "all"
    run("stats", "-p", str(MODELS / "4dl8.cif"), "-o", str(output), "--html")
    assert [p.name for p in output.glob("*.html")] == ["4dl8.html"]
    assert names(read_data(output / "4dl8.html")) == ["AL", "MG", "MG", "NA"]


def test_update_html_from_dictionary(tmp_path: Path) -> None:
    """With --cif, the page shows the monomer with the coordinates from the dictionary."""
    output = tmp_path / "SF4.cif"
    run("update", "-i", str(ROOT / "tests/data/dicts/SF4.cif"), "-o", str(output), "--cif", "--html")
    assert status(output) == "Success"
    data = read_data(tmp_path / "SF4.cif.html")
    assert sorted(names(data)) == ["FE1", "FE2", "FE3", "FE4"]
    for site in data["sites"]:
        for ligand, _, _ in site["classes"][0]["distances"]:
            assert 2.0 < distance(data, site["metal"], ligand) < 2.6


def test_no_html_by_default(tmp_path: Path) -> None:
    output = tmp_path / "SF4.cif"
    run("update", "-i", str(ROOT / "tests/data/dicts/SF4.cif"), "-o", str(output), "--cif")
    assert not list(tmp_path.glob("*.html"))


def test_html_problem_keeps_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(analysis, "write_html", fail)
    output = tmp_path / "af3.json"
    run("stats", "-l", "AF3", "-p", str(MODELS / "4dl8.cif"), "-o", str(output), "--html")
    assert status(output) == "Success"
    assert json.loads(output.read_text())


def test_batch_passes_html() -> None:
    options = {**UPDATE_DEFAULTS, "input": "a.cif", "output": "b.cif"}
    assert _build_update_args(options).html is False
    assert _build_update_args({**options, "html": True}).html is True


def test_deuterium_is_coloured_as_hydrogen() -> None:
    st = gemmi.read_structure(str(MODELS / "4dl8.cif"))
    st[0]["A"][0][0].element = gemmi.Element("D")
    data = build_data(st, json.loads((TUTORIAL / "4dl8_AF3_mc.json").read_text()))
    assert dict((e[0], e[1]) for e in data["elements"])["D"] == "e8e8e8"
