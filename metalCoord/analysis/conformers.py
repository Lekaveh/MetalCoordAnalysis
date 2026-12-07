"""Helpers for altloc conformer sites.

This module imports nothing from ``metalCoord.analysis``, so every analysis
module can use it without creating an import cycle.
"""

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

SITE_KEY_FIELDS = (
    "chain",
    "residue",
    "sequence",
    "icode",
    "altloc",
    "metal",
    "metalElement",
)


def site_key(site: dict) -> tuple:
    """
    Build the hashable key that identifies a metal site dictionary.

    The site fields are those written by ``MetalStats.to_metal_dict()``. The
    ``conformers`` list becomes a tuple, so the key can be used in a dict.

    Args:
        site (dict): The metal site dictionary.

    Returns:
        tuple: The site key.
    """
    return tuple(site.get(k) for k in SITE_KEY_FIELDS) + (
        tuple(site.get("conformers") or ()),
    )


def site_rank(has_donors, weight, conformers=()) -> tuple:
    """
    Sort key for choosing one site of a metal position; smaller is better.

    A site with donors beats an empty one, then the higher conformer weight wins, then
    the letter order. The weight is rounded, so that sums of 32-bit occupancies tie.

    Args:
        has_donors (bool): Whether the site has at least one donor.
        weight (float): Conformer weight of the site.
        conformers (iterable): Altloc letters the site was built for.

    Returns:
        tuple: The sort key.
    """
    return (not has_donors, -round(weight, 3), tuple(conformers))


def clean_altloc(altloc) -> str:
    """Map the blank altloc spellings ("", ".", "?", "\\x00", " ") to ""."""
    altloc = (altloc or "").replace("\x00", "").strip()
    return "" if altloc in (".", "?") else altloc


def clean_icode(icode) -> str:
    """Map the blank insertion code spellings ("", ".", "?", "\\x00", " ") to ""."""
    icode = (icode or "").replace("\x00", "").strip()
    return "" if icode in (".", "?") else icode


@dataclass(frozen=True)
class ConformerPlan:
    """
    How the site of a blank-altloc metal is split into conformers.

    Attributes:
        letters (tuple): The sorted altloc letters to build sites for; () = do not split.
        weights (dict): The weight of each letter.
        inconsistent (bool): True when the labels contradict the conformer convention;
            the site is then not split.
    """

    letters: tuple = ()
    weights: dict = field(default_factory=dict)
    inconsistent: bool = False


def atom_identity(cra, image_idx) -> tuple:
    """
    The identity of an atom shared by all its altloc copies: chain, sequence number,
    insertion code, residue name, atom name and symmetry image.

    Args:
        cra (gemmi.CRA): The atom with its chain and residue.
        image_idx (int): The symmetry image of the atom.

    Returns:
        tuple: The atom identity.
    """
    residue = cra.residue
    return (
        cra.chain.name,
        residue.seqid.num,
        clean_icode(residue.seqid.icode),
        residue.name,
        cra.atom.name,
        image_idx,
    )


def plan_conformers(candidate_marks, all_marks, model, full_occupancy=0.9) -> ConformerPlan:
    """
    Finds the conformer letters of a blank-altloc metal.

    The letters are the altlocs of all copies of every donor-candidate atom. The weight of
    a letter is the mean occupancy of the letter copies of the candidate atoms. A candidate
    atom whose copies are fully present (summed occupancy at least ``full_occupancy``) but
    that has no copy for some letter contradicts the convention: the plan is then marked
    inconsistent.

    Args:
        candidate_marks (list): Neighbour marks of the donor candidates.
        all_marks (list): Every neighbour mark of the metal, of every altloc.
        model (gemmi.Model): The model the marks refer to.
        full_occupancy (float): Summed occupancy from which an atom is fully present.

    Returns:
        ConformerPlan: The plan.
    """
    wanted = {
        atom_identity(mark.to_cra(model), mark.image_idx) for mark in candidate_marks
    }
    copies = defaultdict(dict)  # identity -> {letter: occupancy}
    for mark in all_marks:
        cra = mark.to_cra(model)
        identity = atom_identity(cra, mark.image_idx)
        letter = clean_altloc(cra.atom.altloc)
        if letter and identity in wanted:
            # a dict, so lattice repeats of one copy count once
            copies[identity][letter] = cra.atom.occ

    letters = tuple(sorted({letter for c in copies.values() for letter in c}))
    if not letters:
        return ConformerPlan()

    for c in copies.values():
        # rounded: gemmi stores occupancies as 32-bit floats (0.45 + 0.45 < 0.9)
        if round(sum(c.values()), 3) >= full_occupancy and set(letters) - set(c):
            return ConformerPlan(letters, {}, inconsistent=True)

    weights = {
        letter: float(np.mean([c[letter] for c in copies.values() if letter in c]))
        for letter in letters
    }
    return ConformerPlan(letters, weights)


def donor_key(atom) -> tuple:
    """
    The key of a donor atom used to compare the donor sets of conformer sites: chain,
    residue, sequence number, insertion code, atom name, altloc, symmetry image and
    symmetry operator.

    Args:
        atom (IAtom): The donor atom.

    Returns:
        tuple: The donor key.
    """
    return (
        atom.chain.name,
        atom.residue.name,
        atom.residue.seqid.num,
        clean_icode(atom.residue.seqid.icode),
        atom.atom.name,
        clean_altloc(atom.atom.altloc),
        atom.symmetry,
        atom.symmetry_operator,
    )


def metal_position(site) -> tuple:
    """
    The position of the metal of a site, shared by all its conformer sites and by the
    altloc copies of the metal: chain, sequence number, insertion code and metal name.

    Args:
        site: A site with ``metal``, ``chain`` and ``residue`` (a Ligand or a grouped view).

    Returns:
        tuple: The metal position.
    """
    return (
        site.chain.name,
        site.residue.seqid.num,
        clean_icode(site.residue.seqid.icode),
        site.metal.atom.name,
    )


@dataclass(frozen=True)
class ConformerChoice:
    """
    One way to choose a single site for every metal position of a residue.

    Attributes:
        letters (tuple): The altloc letters of the choice; () when no site is split, ""
            for a metal copy without altloc next to copies with one.
        sites (dict): The site of each metal position.
    """

    letters: tuple
    sites: dict


def site_letters(site) -> tuple:
    """The altloc letters of a site in the choice between sites: "" for an unsplit one."""
    return tuple(site.conformers) or ("",)


def _letter_weight(site, letter) -> float:
    return site.letter_weights[letter] if letter else site.conformer_weight


def _best_site(sites):
    return min(
        sites,
        key=lambda s: site_rank(s.coordination() > 0, s.conformer_weight, s.conformers),
    )


def rank_choices(sites) -> list:
    """
    Ranks the conformer choices of one residue, the best first.

    A letter contributes, at each split position, the site built for it. Letters that
    contribute the same sites form one choice. The choice with more coordinated positions
    wins, then the one with the higher mean weight, then the letter order. A position
    where the choice has no site, or only an empty one while another of its sites has
    donors, keeps its own best site. A metal copy without altloc competes with the
    lettered copies of its position as the letter "".

    Args:
        sites (list): All the sites of the metals of one residue.

    Returns:
        list: The ConformerChoice objects.
    """
    positions = defaultdict(list)
    for site in sites:
        positions[metal_position(site)].append(site)
    split = [p for p, group in positions.items() if any(s.conformers for s in group)]
    if not split:
        return [ConformerChoice((), {p: _best_site(g) for p, g in positions.items()})]

    choices = defaultdict(tuple)  # the contributed site of each split position -> letters
    for letter in sorted({l for p in split for s in positions[p] for l in site_letters(s)}):
        groups = [[s for s in positions[p] if letter in site_letters(s)] for p in split]
        choices[tuple(_best_site(g) if g else None for g in groups)] += (letter,)

    def rank(choice):
        contributed, letters = choice
        coordinated = sum(1 for s in contributed if s and s.coordination())
        # the letter weights, not the site weights: a merged site has the sum of its letters
        weight = np.mean(
            [sum(_letter_weight(s, l) for l in letters) if s else 0 for s in contributed]
        )
        return (-coordinated, -round(float(weight), 3), letters)

    ranked = []
    for contributed, letters in sorted(choices.items(), key=rank):
        chosen = dict(zip(split, contributed))
        for position, group in positions.items():
            site = chosen.get(position)
            if not site or not site.coordination():
                best = _best_site(group)
                if not site or best.coordination():
                    chosen[position] = best
        ranked.append(ConformerChoice(letters, {p: chosen[p] for p in positions}))
    return ranked
