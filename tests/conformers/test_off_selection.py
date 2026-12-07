"""--conformers off and update keep one site per metal position, built for one conformer."""

import json
import subprocess
import sys
from pathlib import Path

import gemmi
import numpy as np
import pytest

from metalCoord.analysis.classify import find_classes_pdb, get_structures
from metalCoord.analysis.conformers import clean_altloc, metal_position
from metalCoord.analysis.structures import CifConsistencyError
from metalCoord.config import Config
from metalCoord.logging import Logger
from synthetic_models import atom, residue, two_altloc_model, write_model

M1, M2 = np.array([20.0, 30.0, 30.0]), np.array([40.0, 30.0, 30.0])
PLANE = [(2.05, 0, 0), (-2.05, 0, 0), (0, 2.05, 0), (0, -2.05, 0)]
UP, TILTED, DOWN = (0, 0, 2.05), (0.4, 0, 2.05), (0, 0, -2.05)
AWAY, AWAY2 = (0, 0, 5), (0, 0, 5.5)


@pytest.fixture(autouse=True)
def config(monkeypatch):
    result = Config()
    monkeypatch.setattr(result, "distance_threshold", 0.5)
    monkeypatch.setattr(result, "conformers", "off")
    monkeypatch.setattr(result, "simple", False)
    monkeypatch.setattr(result, "max_coordination_number", None)
    return result


@pytest.fixture
def warnings(monkeypatch):
    messages = []
    monkeypatch.setattr(Logger, "warning", lambda self, message: messages.append(message))
    return messages


def _copies(name, center, copies):
    """Oxygen atoms from (altloc, occupancy, offset from the center) copies."""
    return [
        atom(name, "O", center + np.array(offset), altloc=altloc, occ=occ)
        for altloc, occ, offset in copies
    ]


def _water(seq, center, *copies):
    return residue("HOH", str(seq), _copies("O", center, copies))


def _plane(seq, center, n=4):
    return [_water(seq + i, center, ("", 1.0, PLANE[i])) for i in range(n)]


def _cluster(*others):
    """One residue with the two magnesium ions M1 and M2, 20 A apart."""
    metals = [atom("M1", "Mg", M1), atom("M2", "Mg", M2)]
    return residue("LIG", "401", [*metals, *others])


def _magnesium(seqid="401", center=M1):
    return residue("MG", seqid, [atom("MG", "Mg", center)])


def _single(*copies, plane=4):
    """MG with blank waters in a plane and one water with altloc copies."""
    return [_magnesium(), *_plane(501, M1, plane), _water(601, M1, *copies)]


def _both(copies1, copies2):
    """The cluster with a plane of waters and one split water at both metals."""
    return [
        _cluster(),
        *_plane(501, M1),
        *_plane(511, M2),
        _water(601, M1, *copies1),
        _water(602, M2, *copies2),
    ]


def _sites(tmp_path, residues, ligand="LIG", **kwargs):
    return get_structures(ligand, write_model(tmp_path, residues, []), **kwargs)[0]


def _chosen(sites):
    """{metal name: (conformers, coordination number)}; every metal has one site."""
    chosen = {s.metal.name: ("".join(s.conformers), s.coordination()) for s in sites}
    assert len(chosen) == len(sites)
    return chosen


def _donors(site):
    return sorted(
        (a.residue.seqid.num, a.atom.name, a.atom.altloc.replace("\x00", ""))
        for a in site.all_ligands
    )


# ---------------------------------------------------------------- one metal


@pytest.mark.parametrize(
    "copies, plane, expected",
    [
        # the heavier conformer, although A is first in the file
        ([("A", 0.3, UP), ("B", 0.7, DOWN)], 4, ("B", 5)),
        # 32-bit occupancies: 0.1 + 0.3 of the merged B+C ties with 0.4
        ([("A", 0.4, UP), ("B", 0.1, AWAY), ("C", 0.3, AWAY2)], 4, ("A", 5)),
        # an empty conformer loses
        ([("A", 0.3, UP), ("B", 0.7, AWAY)], 0, ("A", 1)),
    ],
)
def test_choice_for_one_metal(tmp_path, copies, plane, expected):
    sites = _sites(tmp_path, _single(*copies, plane=plane), "MG")
    assert _chosen(sites) == {"MG": expected}


def test_tie_goes_to_the_first_letter(tmp_path):
    copies = [
        atom("MG", "Mg", M1 + [0.15, 0, 0], altloc="B", occ=0.5),
        atom("MG", "Mg", M1 - [0.15, 0, 0], altloc="A", occ=0.5),
    ]
    copies[0].b_iso = 5  # B is first in the file and has the lower B
    residues = [residue("MG", "401", copies), *_plane(501, M1)]
    (site,) = _sites(tmp_path, residues, "MG")

    assert (site.metal.atom.altloc, site.conformers) == ("A", ("A",))


@pytest.mark.parametrize("mode, letters", [("off", ["A"]), ("auto", ["A", "B"])])
def test_altloc_copies_of_a_metal_are_one_position(tmp_path, config, mode, letters):
    config.conformers = mode
    sites, _ = get_structures("MG", two_altloc_model(tmp_path))

    assert [s.metal.atom.altloc for s in sites] == letters


def _metal_copies(*copies):
    """MG copies (altloc, occupancy) 0.3 A apart, with five blank waters."""
    metals = [
        atom("MG", "Mg", M1 + [0.3 * i - 0.15, 0, 0], altloc=altloc, occ=occ)
        for i, (altloc, occ) in enumerate(copies)
    ]
    return [residue("MG", "401", metals), *_plane(501, M1), _water(505, M1, ("", 1.0, UP))]


@pytest.mark.parametrize(
    "blank, lettered, altloc, message",
    [
        (0.6, 0.4, "", "conformer blank is used, B left out."),
        (0.4, 0.6, "B", "conformer B is used, blank left out."),
    ],
)
def test_metal_copy_without_altloc_competes(
    tmp_path, warnings, blank, lettered, altloc, message
):
    (site,) = _sites(tmp_path, _metal_copies(("", blank), ("B", lettered)), "MG")

    assert clean_altloc(site.metal.atom.altloc) == altloc
    assert len(warnings) == 1 and message in warnings[0]


def test_selection_after_the_coordination_trim(tmp_path, config):
    config.max_coordination_number = 4
    (site,) = _sites(tmp_path, _metal_copies(("A", 0.4), ("B", 0.6)), "MG")

    assert (site.conformers, site.coordination()) == (("B",), 4)


def test_get_metal_skips_an_empty_site(tmp_path, config):
    config.conformers = "auto"
    residues = _single(("A", 0.3, UP), ("B", 0.7, AWAY), plane=0)
    pdb_stats, _ = find_classes_pdb("MG", write_model(tmp_path, residues, []))

    (monomer,) = pdb_stats.monomers()
    assert sorted(m.conformers for m in pdb_stats.metals) == [("A",), ("B",)]
    assert monomer.get_metal("MG").conformers == ("A",)


# ---------------------------------------------------------------- two metals


TWO_METALS = {
    "opposite preferences": (
        [("A", 0.9, UP), ("B", 0.1, DOWN)],
        [("A", 0.4, UP), ("B", 0.6, DOWN)],
        {"M1": ("A", 5), "M2": ("A", 5)},
    ),
    "A and C merged at M1 only": (
        [("A", 0.3, AWAY), ("B", 0.4, UP), ("C", 0.3, AWAY2)],
        [("A", 0.3, UP), ("B", 0.4, TILTED), ("C", 0.3, DOWN)],
        {"M1": ("B", 5), "M2": ("B", 5)},
    ),
    "a letter of both metals beats heavier ones": (
        [("A", 0.3, UP), ("B", 0.7, DOWN)],
        [("A", 0.3, UP), ("C", 0.7, DOWN)],
        {"M1": ("A", 5), "M2": ("A", 5)},
    ),
    "no site for the letter": (
        [("A", 0.7, UP), ("B", 0.3, DOWN)],
        [("C", 0.4, UP), ("D", 0.6, DOWN)],
        {"M1": ("A", 5), "M2": ("D", 5)},
    ),
    "an unsplit metal has no say": (
        [("A", 0.4, UP), ("B", 0.6, DOWN)],
        [("A", 0.9, UP)],
        {"M1": ("B", 5), "M2": ("", 5)},
    ),
}


@pytest.mark.parametrize("case", TWO_METALS)
def test_choice_for_two_metals(tmp_path, config, case):
    copies1, copies2, expected = TWO_METALS[case]
    residues = _both(copies1, copies2)
    off = _sites(tmp_path, residues)
    assert _chosen(off) == expected

    def record(site):
        return metal_position(site), site.conformers, _donors(site)

    config.conformers = "auto"
    auto = [record(s) for s in _sites(tmp_path, residues)]
    assert all(record(s) in auto for s in off)


def test_opposite_empty_conformers(tmp_path, warnings):
    residues = [
        _cluster(),
        _water(601, M1, ("A", 0.7, AWAY), ("B", 0.3, UP)),
        _water(602, M2, ("A", 0.7, UP), ("B", 0.3, AWAY)),
    ]
    assert _chosen(_sites(tmp_path, residues)) == {"M1": ("B", 1), "M2": ("A", 1)}

    (message,) = warnings
    assert "conformer A is used, B left out. M1 keeps conformer B." in message


def test_more_coordinated_metals_beat_the_weight(tmp_path):
    residues = [
        _cluster(),
        *_plane(511, M2),
        _water(601, M1, ("A", 0.3, UP), ("B", 0.7, AWAY)),
        _water(602, M2, ("A", 0.3, UP), ("B", 0.7, DOWN)),
    ]
    assert _chosen(_sites(tmp_path, residues)) == {"M1": ("A", 1), "M2": ("A", 5)}


def test_missing_site_counts_as_zero_weight(tmp_path):
    # A: (0.45 + 0.5) / 2; C: (0.55 + 0) / 2. Both coordinate one metal.
    residues = [
        _cluster(),
        *_plane(501, M1),
        _water(601, M1, ("A", 0.45, UP), ("C", 0.55, DOWN)),
        _water(602, M2, ("A", 0.5, AWAY), ("B", 0.5, UP)),
    ]
    assert _chosen(_sites(tmp_path, residues)) == {"M1": ("A", 5), "M2": ("B", 1)}


def test_best_choice_when_no_letter_is_accepted_everywhere(tmp_path):
    residues = _both(*[[("A", 0.6, UP), ("B", 0.4, DOWN)]] * 2)
    accepted = {("M1", ("A",)), ("M2", ("B",))}
    sites = _sites(
        tmp_path, residues, accepts=lambda s: (s.metal.name, s.conformers) in accepted
    )
    assert _chosen(sites) == {"M1": ("A", 5), "M2": ("A", 5)}


def test_residues_404_and_404c_choose_separately(tmp_path):
    waters = _both(
        [("A", 0.7, UP), ("B", 0.3, DOWN)], [("A", 0.3, UP), ("B", 0.7, DOWN)]
    )[1:]
    metals = [_magnesium("404", M1), _magnesium(gemmi.SeqId(404, "C"), M2)]
    sites = _sites(tmp_path, [*metals, *waters], "MG")

    assert [(str(s.residue.seqid), s.conformers) for s in sites] == [
        ("404", ("A",)),
        ("404C", ("B",)),
    ]


# ---------------------------------------------------------------- warning


def test_one_warning_per_residue(tmp_path, warnings):
    _sites(tmp_path, _both(*TWO_METALS["no site for the letter"][:2]))

    (message,) = warnings
    assert message.startswith("A - LIG - 401: conformer A is used, B, C left out.")
    assert "M2 keeps conformer D." in message and "--conformers auto" in message


def test_letter_merged_at_one_metal_only_is_left_out(tmp_path, warnings):
    residues = _both(
        [("A", 0.5, AWAY), ("B", 0.2, UP), ("C", 0.3, AWAY2)],
        [("A", 0.5, UP), ("B", 0.2, TILTED), ("C", 0.3, DOWN)],
    )
    assert _chosen(_sites(tmp_path, residues)) == {"M1": ("AC", 4), "M2": ("A", 5)}

    (message,) = warnings
    assert "conformer A is used, B, C left out." in message
    assert "keeps" not in message


@pytest.mark.parametrize(
    "mode, copies",
    [
        ("off", [("", 1.0, UP)]),
        ("off", [("A", 0.5, UP)]),
        ("auto", [("A", 0.3, UP), ("B", 0.7, DOWN)]),
    ],
)
def test_no_warning_when_nothing_is_left_out(tmp_path, config, warnings, mode, copies):
    config.conformers = mode
    _sites(tmp_path, _single(*copies), "MG")
    assert warnings == []


# ---------------------------------------------------------------- monomer file


def _own_altloc_monomer(*oxygens):
    """MG A (0.3) and MG B (0.7) in one residue with the given oxygen atoms."""
    metals = [
        atom("MG", "Mg", M1 + [x, 0, 0], altloc=letter, occ=occ)
        for letter, occ, x in (("A", 0.3, -0.15), ("B", 0.7, 0.15))
    ]
    return residue("LIG", "401", [*metals, *oxygens])


@pytest.mark.parametrize("mode", ["off", "auto"])
def test_copy_that_fails_the_cif_check_is_dropped(tmp_path, config, warnings, mode):
    config.conformers = mode
    monomer = _own_altloc_monomer(*_copies("O1", M1, [("A", 0.3, UP)]))
    (site,) = _sites(tmp_path, [monomer], bonds={"MG": ["O1"]})

    assert site.metal.atom.altloc == "A"
    assert _donors(site) == [(401, "O1", "A")]
    assert len(warnings) == 1 and "Altloc B of the metal is skipped" in warnings[0]


@pytest.mark.parametrize("mode", ["off", "auto"])
def test_error_when_every_copy_fails_the_cif_check(tmp_path, config, mode):
    config.conformers = mode
    monomer = _own_altloc_monomer(
        *_copies("O1", M1, [("A", 0.3, UP)]), *_copies("O2", M1, [("B", 0.7, DOWN)])
    )
    with pytest.raises(CifConsistencyError, match="inconsistency"):
        _sites(tmp_path, [monomer], bonds={"MG": ["O1", "O2"]})


# ---------------------------------------------------------------- forced class


# Only the lighter conformer A (CN 5) can be a square pyramid.
LIGHTER_FITS = [("A", 0.3, UP), ("B", 0.7, AWAY)]


def _written(tmp_path, residues, ligand, clazz, **kwargs):
    """{metal name: (conformers, class)} of the JSON sites."""
    path = write_model(tmp_path, residues, [])
    sites = find_classes_pdb(ligand, path, clazz=clazz, **kwargs)[0].json()
    written = {
        s["metal"]: ("".join(s["conformers"]), s["ligands"][0]["class"]) for s in sites
    }
    assert len(written) == len(sites)
    return written


@pytest.mark.parametrize("mode, only_best", [("off", False), ("off", True), ("auto", True)])
def test_forced_class_takes_the_lighter_conformer(tmp_path, config, mode, only_best):
    config.conformers = mode
    residues = _single(*LIGHTER_FITS)

    (site,) = _sites(tmp_path, residues, "MG", only_best=only_best)
    assert site.conformers == ("B",)
    assert _written(
        tmp_path, residues, "MG", "square-pyramid", only_best=only_best
    ) == {"MG": ("A", "square-pyramid")}


def test_forced_class_debug_report_shows_only_the_written_site(tmp_path):
    output = tmp_path / "mg.json"
    path = write_model(tmp_path, _single(*LIGHTER_FITS), [])
    command = [sys.executable, "-m", "metalCoord.run", "--no-progress", "stats"]
    command += ["-l", "MG", "-p", path, "-o", str(output)]
    subprocess.run(
        [*command, "--debug", "--cl", "square-pyramid"],
        capture_output=True,
        text=True,
        check=True,
    )

    debug = json.loads(Path(f"{output}.debug.json").read_text(encoding="utf-8"))
    (traced,) = debug["trace"]["structures"]
    assert traced["metal_site"]["conformers"] == ["A"]
    described = [record["metal_site"]["conformers"] for record in debug["descriptor_info"]]
    assert described and all(conformers == ["A"] for conformers in described)


def test_trial_classification_does_not_log(tmp_path, monkeypatch):
    messages = []
    monkeypatch.setattr(Logger, "info", lambda self, message: messages.append(message))
    # O1 and O2 are bonded, so the site is classified by grouping as well.
    half = np.deg2rad(20)
    x, y = 2.05 * np.cos(half), 2.05 * np.sin(half)
    pair = _copies("O1", M1, [("", 1.0, (x, y, 0))]) + _copies("O2", M1, [("", 1.0, (x, -y, 0))])
    residues = [
        _magnesium(),
        residue("PER", "501", pair),
        *[_water(502 + i, M1, ("", 1.0, offset)) for i, offset in enumerate(PLANE[1:])],
        _water(601, M1, ("A", 0.6, UP), ("B", 0.4, DOWN)),
    ]
    written = _written(tmp_path, residues, "MG", "square-pyramid")

    assert written == {"MG": ("A", "square-pyramid")}
    assert sum("centroid grouping" in message for message in messages) == 1


def test_forced_class_must_fit_both_metals(tmp_path):
    residues = _both(
        [("A", 0.7, UP), ("B", 0.3, DOWN)], [("A", 0.7, AWAY), ("B", 0.3, UP)]
    )
    assert _chosen(_sites(tmp_path, residues)) == {"M1": ("A", 5), "M2": ("A", 4)}
    assert _written(tmp_path, residues, "LIG", "square-pyramid") == {
        "M1": ("B", "square-pyramid"),
        "M2": ("B", "square-pyramid"),
    }


@pytest.mark.parametrize(
    "copies, letter",
    [([("", 1.0, DOWN)], ""), ([("A", 0.3, DOWN), ("B", 0.7, (0.3, 0, -2.05))], "A")],
)
def test_metal_that_never_takes_the_class_does_not_block(tmp_path, copies, letter):
    # M2 has six donors in its own residue, which are never cleaned: no class, no error.
    oxygens = [
        oxygen
        for i, offset in enumerate([*PLANE, UP])
        for oxygen in _copies(f"O{i}", M2, [("", 1.0, offset)])
    ]
    residues = [
        _cluster(*oxygens, *_copies("O9", M2, copies)),
        *_plane(501, M1),
        _water(601, M1, *LIGHTER_FITS),
    ]
    written = _written(tmp_path, residues, "LIG", "square-pyramid")

    assert written["M1"] == ("A", "square-pyramid")
    assert written["M2"] == (letter, "")


def test_forced_class_that_fits_no_conformer_raises(tmp_path):
    with pytest.raises(ValueError, match="octahedral"):
        _written(tmp_path, _single(*LIGHTER_FITS), "MG", "octahedral")


def test_most_common_is_not_a_forced_class(tmp_path):
    # B has CN 3; A has CN 1, for which there is no most common class.
    residues = [
        _magnesium(),
        _water(601, M1, ("A", 0.7, UP), ("B", 0.3, TILTED)),
        _water(602, M1, ("A", 0.7, (5, 0, 0)), ("B", 0.3, PLANE[0])),
        _water(603, M1, ("A", 0.7, (-5, 0, 0)), ("B", 0.3, PLANE[1])),
    ]
    for clazz in (None, "most_common"):
        assert _written(tmp_path, residues, "MG", clazz)["MG"][0] == "A"


@pytest.mark.parametrize(
    "copies, tested",
    [
        ([("", 1.0, UP)], []),
        ([("A", 0.5, UP)], []),
        ([("A", 0.3, UP), ("B", 0.7, DOWN)], [("B",), ("A",)]),
    ],
)
def test_accepts_is_called_only_when_there_is_a_choice(tmp_path, copies, tested):
    calls = []

    def accepts(site):
        calls.append(site.conformers)
        return False

    (site,) = _sites(tmp_path, _single(*copies), "MG", accepts=accepts)

    assert calls == tested
    assert site.conformers == (tested[0] if tested else ())
