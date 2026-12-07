"""Step 5: a blank metal is split into one site per altloc conformer of its donors."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from metalCoord.analysis.classify import find_classes_pdb, get_structures
from metalCoord.analysis.grouping import create_grouped_view
from metalCoord.analysis.structures import CifConsistencyError
from metalCoord.config import Config
from metalCoord.logging import Logger
from synthetic_models import atom, residue, write_model

CENTER = np.array([30.0, 30.0, 30.0])
UP, DOWN = (0, 0, 2.05), (0, 0, -2.05)
PLANE = [(2.05, 0, 0), (-2.05, 0, 0), (0, 2.05, 0), (0, -2.05, 0)]
PLANE_DONORS = [(501 + i, "O", "") for i in range(4)]


@pytest.fixture(autouse=True)
def config(monkeypatch):
    """The CLI distance threshold, with the split switched on."""
    result = Config()
    monkeypatch.setattr(result, "distance_threshold", 0.5)
    monkeypatch.setattr(result, "conformers", "auto")
    monkeypatch.setattr(result, "simple", False)
    monkeypatch.setattr(result, "max_coordination_number", None)
    return result


@pytest.fixture
def warnings(monkeypatch):
    messages = []
    monkeypatch.setattr(Logger, "warning", lambda self, message: messages.append(message))
    return messages


def _atoms(name, element, copies):
    """Atoms from (altloc, occupancy, offset from the metal) copies."""
    return [
        atom(name, element, CENTER + np.array(offset), altloc=altloc, occ=occ)
        for altloc, occ, offset in copies
    ]


def _water(seq, *copies):
    return residue("HOH", str(seq), _atoms("O", "O", copies))


def _plane(n=4):
    return [_water(501 + i, ("", 1.0, offset)) for i, offset in enumerate(PLANE[:n])]


def _metal(element="Zn", **kwargs):
    name = element.upper()
    return residue(name, "401", [atom(name, element, CENTER, **kwargs)])


def _p1_residues(element="Zn"):
    """The P1 model: four blank waters in a plane, water 601 A above and B below."""
    return [_metal(element), *_plane(), _water(601, ("A", 0.5, UP), ("B", 0.5, DOWN))]


def _moved_residues(element="Zn"):
    """Water 601 A (0.7) coordinates; its copy B (0.3) has moved out of range."""
    return [
        _metal(element),
        *_plane(),
        _water(601, ("A", 0.7, UP), ("B", 0.3, (0, 0, 5))),
    ]


def _sites(tmp_path, residues, ligand="ZN", **kwargs):
    return get_structures(ligand, write_model(tmp_path, residues, []), **kwargs)[0]


def _donors(site):
    return sorted(
        (a.residue.seqid.num, a.atom.name, a.atom.altloc.replace("\x00", ""))
        for a in site.all_ligands
    )


def _summary(sites):
    return [(s.conformers, s.coordination()) for s in sites]


# ---------------------------------------------------------------- letters


@pytest.mark.parametrize("simple", [False, True])
def test_p1_model_gives_one_site_per_conformer(tmp_path, config, simple):
    config.simple = simple
    sites = _sites(tmp_path, _p1_residues())

    assert _summary(sites) == [(("A",), 5), (("B",), 5)]
    for site in sites:
        assert site.conformer_weight == pytest.approx(0.5)
        assert site.conformer_flags == ()
        assert [d for d in _donors(site) if d[0] == 601] == [
            (601, "O", site.conformers[0])
        ]


def test_off_keeps_one_conformer(tmp_path, config):
    config.conformers = "off"
    (site,) = _sites(tmp_path, _p1_residues())

    assert _summary([site]) == [(("A",), 5)]
    assert _donors(site) == PLANE_DONORS + [(601, "O", "A")]


def test_far_residue_gives_no_phantom_site(tmp_path):
    far = _water(701, ("A", 0.4, (8, 0, 0)), ("B", 0.3, (8, 1, 0)), ("C", 0.3, (8, 0, 1)))

    assert _summary(_sites(tmp_path, [*_p1_residues(), far])) == [
        (("A",), 5),
        (("B",), 5),
    ]


def test_peripheral_side_chain_gives_no_fallback(tmp_path):
    coordinating = residue(
        "SER",
        "504",
        _atoms("O", "O", [("", 1.0, PLANE[3])])
        + _atoms("OG", "O", [("C", 0.5, (0, -5, 0)), ("D", 0.5, (1, -5, 0))]),
    )
    sites = _sites(
        tmp_path,
        [
            _metal(),
            *_plane(3),
            coordinating,
            _water(601, ("A", 0.5, UP), ("B", 0.5, DOWN)),
        ],
    )

    assert _summary(sites) == [(("A",), 5), (("B",), 5)]
    assert all(site.conformer_flags == () for site in sites)


def test_letters_of_non_candidates_do_not_split(tmp_path):
    outside = _water(601, ("A", 0.5, (0, 0, 4)), ("B", 0.5, (0, 0, -4)))
    (site,) = _sites(tmp_path, [_metal(occ=0.8), *_plane(), outside])

    assert _summary([site]) == [((), 4)]
    assert site.conformer_weight == pytest.approx(0.8)


@pytest.mark.parametrize("mode", ["off", "auto"])
def test_single_partial_water_is_unchanged(tmp_path, config, mode):
    config.conformers = mode
    residues = [_metal(occ=0.8), *_plane(), _water(601, ("A", 0.5, UP))]
    (site,) = _sites(tmp_path, residues)

    assert _summary([site]) == [((), 5)]
    assert _donors(site) == PLANE_DONORS + [(601, "O", "A")]
    assert site.conformer_weight == pytest.approx(0.8)
    assert site.conformer_flags == ()


@pytest.mark.parametrize("mode", ["off", "auto"])
def test_metal_with_own_altloc_is_unchanged(tmp_path, config, mode):
    config.conformers = mode
    residues = [_metal(altloc="A", occ=0.6), *_p1_residues()[1:]]
    (site,) = _sites(tmp_path, residues)

    assert _summary([site]) == [(("A",), 5)]
    assert _donors(site) == PLANE_DONORS + [(601, "O", "A")]
    assert site.conformer_weight == pytest.approx(0.6)


# ---------------------------------------------------------------- fallback


@pytest.mark.parametrize("mode", ["off", "auto"])
@pytest.mark.parametrize("occupancies", [(0.5, 0.5), (0.45, 0.45)])
def test_inconsistent_letters_fall_back_to_the_mixed_site(
    tmp_path, config, warnings, occupancies, mode
):
    config.conformers = mode
    occ1, occ2 = occupancies
    residues = [
        _metal(),
        *_plane(2),
        _water(601, ("A", occ1, UP), ("B", occ2, DOWN)),
        _water(602, ("C", occ1, PLANE[2]), ("D", occ2, PLANE[3])),
    ]
    (site,) = _sites(tmp_path, residues)

    assert _summary([site]) == [((), 6)]
    assert site.conformer_flags == ("inconsistent-letters",)
    assert len(warnings) == 1 and "not consistent" in warnings[0]
    copies = [(601, "O", "A"), (601, "O", "B"), (602, "O", "C"), (602, "O", "D")]
    assert _donors(site) == PLANE_DONORS[:2] + copies


# ---------------------------------------------------------------- collapse


def test_conformers_with_identical_donors_collapse(tmp_path):
    moved = _water(
        601, ("A", 0.4, UP), ("B", 0.35, (0, 0, 5)), ("C", 0.25, (0, 0, -5))
    )
    sites = _sites(tmp_path, [_metal(), *_plane(), moved])

    assert _summary(sites) == [(("A",), 5), (("B", "C"), 4)]
    assert [s.conformer_weight for s in sites] == pytest.approx([0.4, 0.6])


# ---------------------------------------------------------------- CIF bonds


def _monomer(*atoms):
    return residue("LIG", "401", [atom("ZN", "Zn", CENTER), *atoms])


@pytest.mark.parametrize("simple", [False, True])
def test_distant_cif_donor_is_split(tmp_path, config, simple):
    config.simple = simple
    monomer = _monomer(
        *_atoms("O1", "O", [("A", 0.5, (0, 0, 3.8)), ("B", 0.5, (3.8, 0, 0))])
    )
    sites = _sites(tmp_path, [monomer], "LIG", bonds={"ZN": ["O1"]})

    assert [(s.conformers, _donors(s)) for s in sites] == [
        (("A",), [(401, "O1", "A")]),
        (("B",), [(401, "O1", "B")]),
    ]


def test_atoms_that_cannot_be_donors_give_no_letters(tmp_path):
    # With CIF bonds, C1 is in the shell but is not prescribed: never a donor.
    monomer = _monomer(
        *_atoms("O1", "O", [("A", 0.5, UP), ("B", 0.5, DOWN)]),
        *_atoms("C1", "C", [("C", 0.5, (2.5, 0, 0)), ("D", 0.5, (0, 2.5, 0))]),
    )
    sites = _sites(tmp_path, [monomer], "LIG", bonds={"ZN": ["O1"]})

    assert _summary(sites) == [(("A",), 1), (("B",), 1)]


def test_conformer_lacking_a_cif_donor_is_dropped(tmp_path, warnings):
    monomer = _monomer(
        *_atoms("O1", "O", [("A", 0.4, UP)]),
        *_atoms("O2", "O", [("A", 0.4, PLANE[0]), ("B", 0.6, PLANE[1])]),
    )
    (site,) = _sites(tmp_path, [monomer], "LIG", bonds={"ZN": ["O1", "O2"]})

    assert site.conformers == ("A",)
    assert site.conformer_weight == pytest.approx(0.4)
    assert _donors(site) == [(401, "O1", "A"), (401, "O2", "A")]
    assert len(warnings) == 1 and "Conformer B is skipped" in warnings[0]


def test_error_when_every_conformer_fails_the_cif_check(tmp_path, warnings):
    monomer = _monomer(
        *_atoms("O1", "O", [("A", 0.5, UP)]),
        *_atoms("O2", "O", [("B", 0.5, DOWN)]),
    )
    with pytest.raises(CifConsistencyError):
        _sites(tmp_path, [monomer], "LIG", bonds={"ZN": ["O1", "O2"]})
    assert len(warnings) == 2


@pytest.mark.parametrize("mode", ["off", "auto"])
def test_cif_check_raises_a_value_error_subclass(tmp_path, config, mode):
    config.conformers = mode
    assert issubclass(CifConsistencyError, ValueError)
    monomer = _monomer(*_atoms("O1", "O", [("", 1.0, UP)]))
    with pytest.raises(CifConsistencyError, match="inconsistency"):
        _sites(tmp_path, [monomer], "LIG", bonds={"ZN": ["O1", "O2"]})


# ---------------------------------------------------------------- one site of many


def test_only_best_keeps_the_heavier_conformer(tmp_path):
    residues = _moved_residues()
    sites = _sites(tmp_path, residues)
    assert _summary(sites) == [(("A",), 5), (("B",), 4)]
    assert [s.conformer_weight for s in sites] == pytest.approx([0.7, 0.3])
    # the mean occupancy alone would choose B
    assert sites[0].mean_occ() < sites[1].mean_occ()

    (best,) = _sites(tmp_path, residues, only_best=True)
    assert best.conformers == ("A",)


def test_only_best_compares_residues_by_mean_occupancy(tmp_path):
    # The winner of 401 is A (mean occupancy 0.95). Its site B (1.00) must not
    # compete with the unsplit site 402 (0.975).
    shift = np.array([0, 15, 0])
    second = [residue("ZN", "402", [atom("ZN", "Zn", CENTER + shift, occ=0.9)])]
    for i, offset in enumerate(PLANE[:3]):
        second.append(_water(801 + i, ("", 1.0, shift + offset)))
    (best,) = _sites(tmp_path, [*_moved_residues(), *second], only_best=True)

    assert best.residue.seqid.num == 402


def test_name_based_helpers_pick_the_heavier_conformer(tmp_path):
    path = write_model(tmp_path, _moved_residues("Mg"), [])
    pdb_stats, _ = find_classes_pdb("MG", path)

    (monomer,) = pdb_stats.monomers()
    assert monomer.len() == 2
    assert monomer.metal_names() == ["MG"]
    assert monomer.get_metal("MG").conformers == ("A",)


# ---------------------------------------------------------------- derived sites


def test_split_fields_survive_clean_the_farthest(tmp_path):
    for site in _sites(tmp_path, _moved_residues()):
        cleaned = site.clean_the_farthest(n=1)
        assert cleaned.coordination() == site.coordination() - 1
        assert cleaned.conformers == site.conformers
        assert cleaned.conformer_weight == site.conformer_weight
        assert cleaned.conformer_flags == site.conformer_flags


def test_coordination_trim_keeps_both_sites_in_the_stats(tmp_path, config):
    config.max_coordination_number = 4
    residues = [
        _metal("Mg"),
        *_plane(),
        _water(601, ("A", 0.5, (0, 0, 1.95)), ("B", 0.5, (0, 0, -1.95))),
    ]
    pdb_stats, _ = find_classes_pdb("MG", write_model(tmp_path, residues, []))

    assert sorted(site["conformers"] for site in pdb_stats.json()) == [["A"], ["B"]]
    assert [site["conformer_weight"] for site in pdb_stats.json()] == [0.5, 0.5]


# ---------------------------------------------------------------- grouping


def _bridge():
    """Blank O1 and O2, linked by C1.B only; C1.A points away."""
    half = np.deg2rad(35)
    x, y = 2.1 * np.cos(half), 2.1 * np.sin(half)
    return residue(
        "LIG",
        "701",
        _atoms("O1", "O", [("", 1.0, (x, y, 0))])
        + _atoms("O2", "O", [("", 1.0, (x, -y, 0))])
        + _atoms("C1", "C", [("A", 0.5, (x + 3, 0, 0)), ("B", 0.5, (x + 0.75, 0, 0))]),
    )


def _groups(site):
    view = create_grouped_view(site)
    if view is None:
        return []
    return [[a.atom.name for a in group] for group in view.groups if len(group) > 1]


def test_grouping_path_stays_in_the_conformer_of_the_site(tmp_path, config):
    config.distance_threshold = 0.2  # C1 is outside the shell
    water = _water(601, ("A", 0.5, UP), ("B", 0.5, DOWN))
    sites = _sites(tmp_path, [_metal(), _bridge(), water])

    assert _summary(sites) == [(("A",), 3), (("B",), 3)]
    assert [_groups(site) for site in sites] == [[], [["O1", "O2"]]]


def test_grouping_of_an_unsplit_site_is_unchanged(tmp_path, config):
    config.distance_threshold = 0.2
    (site,) = _sites(tmp_path, [_metal(), _bridge(), _water(601, ("", 1.0, UP))])

    assert _summary([site]) == [((), 3)]
    assert _groups(site) == [["O1", "O2"]]


# ---------------------------------------------------------------- forced class


def test_forced_class_skips_only_the_conformer_that_cannot_take_it(tmp_path, warnings):
    path = write_model(tmp_path, _moved_residues("Mg"), [])
    pdb_stats, _ = find_classes_pdb("MG", path, clazz="square-pyramid")

    (site,) = pdb_stats.json()
    assert site["conformers"] == ["A"]
    assert site["ligands"][0]["class"] == "square-pyramid"
    assert len(warnings) == 1 and "conformers: B" in warnings[0]


def test_forced_class_that_no_conformer_can_take_is_an_error(tmp_path, warnings):
    path = write_model(tmp_path, _moved_residues("Mg"), [])
    with pytest.raises(ValueError, match="octahedral"):
        find_classes_pdb("MG", path, clazz="octahedral")


def test_forced_class_error_of_a_lone_site_is_not_hidden(tmp_path, warnings):
    # 401 fits the class; 402 is another metal position and fails as before.
    shift = np.array([0, 15, 0])
    lone = [residue("MG", "402", [atom("MG", "Mg", CENTER + shift)])]
    for i, offset in enumerate(PLANE[:3]):
        lone.append(_water(801 + i, ("", 1.0, shift + offset)))
    path = write_model(tmp_path, [*_moved_residues("Mg"), *lone], [])
    with pytest.raises(ValueError, match="square-pyramid"):
        find_classes_pdb("MG", path, clazz="square-pyramid")


# ---------------------------------------------------------------- command line


def _run_stats(tmp_path, *options):
    output = tmp_path / "mg.json"
    command = [sys.executable, "-m", "metalCoord.run", "--no-progress", "stats"]
    command += ["-l", "MG", "-p", write_model(tmp_path, _moved_residues("Mg"), [])]
    subprocess.run(
        [*command, "-o", str(output), *options],
        capture_output=True,
        text=True,
        check=True,
    )
    return output


def test_cli_default_is_off(tmp_path):
    (site,) = json.loads(_run_stats(tmp_path).read_text(encoding="utf-8"))
    assert site["conformers"] == ["A"]
    assert site["conformer_weight"] == 0.7


def test_cli_auto_with_debug_traces_every_conformer(tmp_path):
    output = _run_stats(tmp_path, "--conformers", "auto", "--debug")

    sites = json.loads(output.read_text(encoding="utf-8"))
    assert sorted(site["conformers"] for site in sites) == [["A"], ["B"]]
    debug = json.loads(Path(f"{output}.debug.json").read_text(encoding="utf-8"))
    traced = [item["metal_site"] for item in debug["trace"]["structures"]]
    assert [(s["conformers"], s["conformer_weight"]) for s in traced] == [
        (["A"], 0.7),
        (["B"], 0.3),
    ]


def test_batch_options_carry_the_conformer_mode():
    from metalCoord.cli.commands import batch

    for defaults, build, required in (
        (batch.STATS_DEFAULTS, batch._build_stats_args, {"pdb": "x", "output": "y"}),
        (batch.UPDATE_DEFAULTS, batch._build_update_args, {"input": "x", "output": "y"}),
    ):
        assert build({**defaults, **required}).conformers == "off"
        values = batch._validate_effective_common({**defaults, "conformers": "auto"}, "job")
        assert build({**values, **required}).conformers == "auto"
        with pytest.raises(batch.BatchConfigError, match="conformers"):
            batch._validate_effective_common({**defaults, "conformers": "all"}, "job")
