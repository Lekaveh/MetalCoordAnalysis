from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Tuple


import gemmi
import numpy as np

from metalCoord.analysis.conformers import (
    ConformerPlan,
    clean_altloc,
    clean_icode,
    donor_key,
    metal_position,
    plan_conformers,
    rank_choices,
    site_letters,
)
from metalCoord.cif.utils import ATOM_ID, TYPE_SYMBOL, COORDS
from metalCoord.config import Config
from metalCoord.logging import Logger

# Chelate-apex filter: the central atom of a connected three-donor group A-C-B is not a
# donor when the group is a chelate bite whose apex is turned away from the metal.
APEX_ANGLE_CUT = 105.0  # degrees; central angle above this flags an apex
APEX_PLANE_CUT = 30.0  # degrees; metal out-of-plane tilt below this = metal in plane
APEX_MAX_ANGLE = 170.0  # degrees; above this the A-C-B plane is numerically unstable
APEX_MIN_SEPARATION = 0.5  # angstrom; closer than this the atoms are overlapping copies
APEX_BOND_SCALE = 1.3  # covalent-radii multiplier defining a donor-donor bond

# Flag of a site that was not split because its altloc labels contradict each other.
INCONSISTENT_LETTERS = "inconsistent-letters"


class IAtom(ABC):
    """Abstract base class representing an atom in a molecular structure."""

    @property
    @abstractmethod
    def atom(self):
        """Get the atom identifier."""

    @property
    @abstractmethod
    def name(self):
        """Get the name of the atom."""

    @property
    @abstractmethod
    def element(self):
        """Get the element of the atom."""

    @property
    @abstractmethod
    def residue(self):
        """Get the residue the atom belongs to."""

    @property
    @abstractmethod
    def chain(self):
        """Get the chain the atom belongs to."""

    @property
    @abstractmethod
    def symmetry(self):
        """Get if the atom comes from the symmetry."""

    @property
    @abstractmethod
    def translation(self):
        """Get the translation vector of the atom."""

    @property
    @abstractmethod
    def symmetry_operator(self):
        """Get the symmetry operator of the atom."""

    @property
    def pos(self):
        """Get the position of the atom."""

    def is_same_locant(self, atom):
        """
        Check if the atom is the same locant as another atom.

        Args:
            IAtom (IAtom): The other atom to compare with.

        Returns:
            bool: True if the atoms are the same locant, False otherwise.
        """
        return same_residue(self, atom) and self.symmetry == atom.symmetry


class Atom(IAtom):
    """
    Represents an atom in a molecular structure.

    Attributes:
        atom (gemmi.Atom): The atom.
        residue (gemmi.Residue): The name of the residue the atom belongs to.
        chain (gemi.Chain): The chain identifier of the atom.
        mark (gemmi.NeighborSearch.Mark): The mark associated with the atom.
        st (gemmi.Structure): The structure the atom belongs to.
        metal (gemmi.Atom, optional): The metal atom associated with this atom, if any.
    """

    def __init__(
        self,
        atom: gemmi.Atom,
        residue: gemmi.Residue,
        chain: gemmi.Chain,
        mark: gemmi.NeighborSearch.Mark,
        st: gemmi.Structure,
        metal: gemmi.Atom = None,
    ):
        self._atom = atom
        self._residue = residue
        self._chain = chain
        self._mark = mark
        self._mark_pos = (
            gemmi.Position(mark.pos.x, mark.pos.y, mark.pos.z) if mark else None
        )
        self._symmetry = mark.image_idx if mark else 0
        self._st = st
        self._metal = metal

        self._symmetry_operator = (
            list(st.find_spacegroup().operations())[self._symmetry].triplet()
        ) if self._symmetry != 0 else "x,y,z"

    @property
    def atom(self):
        """
        Get the atom associated with this structure.

        Returns:
            The atom object associated with this structure.
        """
        return self._atom

    @property
    def name(self):
        """
        Get the name of the atom.

        Returns:
            The name of the atom.
        """
        return self._atom.name

    @property
    def element(self):
        """
        Get the element of the atom.

        Returns:
            The element of the atom.
        """
        return self._atom.element.name

    @property
    def residue(self):
        """
        Returns the residue associated with the structure.

        Returns:
            The residue object associated with the structure.
        """
        return self._residue

    @property
    def chain(self):
        """
        Returns the chain associated with the structure.

        Returns:
            str: The chain identifier.
        """
        return self._chain

    @property
    def symmetry(self):
        """
        Returns if the atom comes from the symmetry.

        Returns:
            bool: The symmetry copy of the atom.
        """
        return self._symmetry

    @property
    def translation(self):
        """
        Get the translation vector of the atom.

        Returns:
            tuple: The translation vector of the atom.
        """
        if self.symmetry:
            return self._st.cell.find_nearest_pbc_image(
                self._metal.pos, self._atom.pos, self.symmetry
            ).pbc_shift

        return (0, 0, 0)

    @property
    def symmetry_operator(self):
        """
        Get the symmetry operator of the atom.

        Returns:
            str: The symmetry operator of the atom.
        """

        def vector_to_symop(vec):
            """
            Convert numeric translation vector (tx, ty, tz)
            into symmetry string like 'x+1/2, y-1, z+3/4'.
            Keeps signs as-is (no mod 1 wrapping).
            """
            axes = ["x", "y", "z"]
            parts = []
            for axis, val in zip(axes, vec):
                if val == 0:
                    parts.append(axis)
                elif val > 0:
                    parts.append(f"{axis}+{val:g}")
                else:
                    parts.append(f"{axis}{val:g}")  # val already includes '-'
            return ", ".join(parts)

        if self.symmetry:
            return (
                gemmi.Op(vector_to_symop(self.translation))
                .combine(gemmi.Op(self._symmetry_operator))
                .triplet()
            )
        return self._symmetry_operator

    @property
    def pos(self):
        """
        Returns the position of the atom.

        Returns:if
            np.array: The position of the atom.
        """

        if self._mark_pos and self._metal:
            if self.symmetry:
                return self._st.cell.find_nearest_pbc_position(
                    self._metal.pos, self._mark_pos, 0
                )
        return self._atom.pos

    @property
    def structure(self):
        """
        Returns the parent gemmi structure for model-derived atoms.
        """
        return self._st


class CifAtom(IAtom):
    """
     Represents an atom in a molecular structure.

    Attributes:
        atom (gemmi.Atom): The atom object.
        residue (gemmi.Residue): The residue the atom belongs to.
        chain (gemmi.Chain): The chain the atom belongs to.
    """

    def __init__(self, atom: gemmi.Atom, residue: gemmi.Residue, chain: gemmi.Chain):
        self._atom = atom
        self._residue = residue
        self._chain = chain

    @property
    def atom(self):
        """
        Get the atom associated with this structure.

        Returns:
            The atom object associated with this structure.
        """
        return self._atom

    @property
    def residue(self):
        """
        Returns the residue associated with the structure.

        Returns:
            The residue object associated with the structure.
        """
        return self._residue

    @property
    def chain(self):
        """
        Returns the chain associated with the structure.

        Returns:
            str: The chain identifier.
        """
        return self._chain

    @property
    def symmetry(self):
        """
        Returns if the atom comes from the symmetry.

        Returns:
            bool: The symmetry copy of the atom.
        """
        return 0

    @property
    def translation(self):
        """
        Get the translation vector of the atom.

        Returns:
            tuple: The translation vector of the atom.
        """
        return (0, 0, 0)

    @property
    def symmetry_operator(self):
        """
        Get the symmetry operator of the atom.

        Returns:
            str: The symmetry operator of the atom.
        """
        return "x,y,z"

    @property
    def pos(self):
        """
        Returns the position of the atom.

        Returns:
            np.array: The position of the atom.
        """
        return self._atom.pos

    @property
    def name(self):
        """
        Get the name of the atom.

        Returns:
            The name of the atom.
        """
        return self._atom.name

    @property
    def element(self):
        """
        Get the element of the atom.

        Returns:
            The element of the atom.
        """
        return self._atom.element.name


class Ligand:
    """The `Ligand` class represents a metal coordination structure with ligands and extra ligands.
    Attributes:
        _metal (IAtom): The metal atom associated with the structure.
        _ligands (list): A list of ligand atoms.
        _extra_ligands (list): A list of extra ligand atoms.
    """

    def __init__(self, metal: IAtom) -> None:
        self._metal = metal
        self._ligands = []
        self._extra_ligands = []
        self._nonmetal_bonds = {}
        self._conformers = ()
        self._conformer_weight = float(metal.atom.occ)
        self._conformer_flags = ()
        self._letter_weights = {}

    def copy_conformer_fields(self, other: "Ligand") -> None:
        """
        Copy the conformer fields of another site to this one.

        Args:
            other (Ligand): The site to copy the fields from.
        """
        self._conformers = other.conformers
        self._conformer_weight = other.conformer_weight
        self._conformer_flags = other.conformer_flags
        self._letter_weights = other.letter_weights

    def clean_the_farthest(self, free: bool = False, n: int = 1) -> "Ligand":
        """
        Cleans the n farthest ligands from the metal coordination.

        Args:
            free (bool, optional): If True, includes ligands from both self._ligands and self._extra_ligands.
                                If False, includes only ligands from self._extra_ligands. Default is False.
            n (int, optional): Number of farthest ligands to remove. Default is 1.

        Returns
            Ligand: A new Ligand object with the n farthest ligands removed.

        """
        atoms = self._ligands + self._extra_ligands if free else self._extra_ligands
        # Sort the ligands by distance and get the atoms of the n farthest
        to_delete_atoms = [
            l[0]
            for l in sorted(
                [[l, self._cov_dist_coeff(l)] for l in atoms],
                key=lambda x: x[1],
                reverse=True,
            )[:n]
        ]
        cleaned_ligand = Ligand(self._metal)
        cleaned_ligand.nonmetal_bonds = self._nonmetal_bonds
        cleaned_ligand.copy_conformer_fields(self)

        for l in self._ligands:
            if free:
                if l not in to_delete_atoms:
                    cleaned_ligand.add_ligand(l)
            else:
                cleaned_ligand.add_ligand(l)
        for l in self._extra_ligands:
            if l not in to_delete_atoms:
                cleaned_ligand.add_extra_ligand(l)

        return cleaned_ligand

    def _euclidean(self, atom1: IAtom, atom2: IAtom) -> float:
        """
        Calculates the Euclidean distance between two atoms.

        Args:
            atom1 (IAtom): The first atom.
            atom2 (IAtom): The second atom.

        Returns:
            The Euclidean distance between the two atoms.
        """
        return np.sqrt((atom1.pos - atom2.pos).dot(atom1.pos - atom2.pos))

    def _dist(self, l: IAtom):
        """
        Calculates the distance between the metal and a ligand atom.

        Args:
            l (IAtom): The ligand atom.

        Returns:
            The distance between the metal and the ligand atom.
        """
        return self._euclidean(self.metal, l)

    def _cov_dist(self, l: IAtom):
        """
        Calculates the covalent distance between the metal and a ligand atom.

        Args:
            l (IAtom): The ligand atom.

        Returns:
            The covalent distance between the metal and the ligand atom.
        """
        return (
            gemmi.Element(self.metal.atom.element.name).covalent_r
            + gemmi.Element(l.atom.element.name).covalent_r
        )

    def _cov_dist_coeff(self, l: IAtom):
        """
        Calculates the covalent distance coefficient between the metal and a ligand atom.

        Args:
            l (IAtom): The ligand atom.

        Returns:
            The covalent distance coefficient between the metal and the ligand atom.
        """
        return self._euclidean(self.metal, l) / self._cov_dist(l)

    def cov_dist_coeffs(self):
        """
        Calculates the covalent distance coefficients for all extra ligands.

        Returns:
            A dictionary containing the covalent distance coefficients for each extra ligand.
        """
        return {l.atom.name: self._cov_dist_coeff(l) for l in self._extra_ligands}

    @property
    def metal(self):
        """
        Returns the metal associated with the structure.

        Returns:
            The metal element.
        """
        return self._metal

    @property
    def residue(self):
        """
        Returns the residue associated with the structure.

        Returns:
            The residue object associated with the structure.
        """
        return self._metal.residue

    @property
    def chain(self):
        """
        Returns the chain associated with the structure.

        Returns:
            str: The chain associated with the structure.
        """
        return self._metal.chain

    @property
    def ligands(self):
        """
        Generator that yields each ligand associated with the metal.

        Yields:
            Each ligand atom.
        """
        for ligand in self._ligands:
            yield ligand

    @property
    def extra_ligands(self):
        """
        Generator that yields each extra ligand associated with the metal.

        Yields:
            Each extra ligand atom.
        """
        for ligand in self._extra_ligands:
            yield ligand

    @property
    def all_ligands(self):
        """
        Generator that yields each ligand and extra ligand associated with the metal.

        Yields:
            Each ligand and extra ligand atom.
        """
        for ligand in self._ligands + self._extra_ligands:
            yield ligand

    @property
    def ligands_len(self):
        """
        Returns the number of ligands associated with the metal.

        Returns:
            The number of ligands.
        """
        return len(self._ligands)

    def add_ligand(self, ligand: IAtom):
        """
        Adds a ligand to the structure.

        Args:
            ligand (IAtom): The ligand to add.
        """

        # if self.metal.atom.occ < 1 and ligand.symmetry and (ligand.atom.occ + self.metal.atom.occ) <= 1.0:
        #     return

        self._ligands.append(ligand)
        self._ligands = sorted(self._ligands, key=lambda x: x.atom.name)

    def add_extra_ligand(self, ligand: IAtom):
        """
        Adds an extra ligand to the structure.

        Args:
            ligand (IAtom): The extra ligand to add.
        """

        self._extra_ligands.append(ligand)
        self._extra_ligands = sorted(self._extra_ligands, key=lambda x: x.atom.name)

    @property
    def nonmetal_bonds(self):
        """
        Optional non-metal connectivity from CIF _chem_comp_bond.
        """
        return self._nonmetal_bonds

    @nonmetal_bonds.setter
    def nonmetal_bonds(self, bonds: dict):
        self._nonmetal_bonds = bonds or {}

    @property
    def conformers(self) -> tuple:
        """
        Altloc letters the site was built for; empty when the site is not split.
        """
        return self._conformers

    @conformers.setter
    def conformers(self, letters) -> None:
        self._conformers = tuple(sorted(letters or ()))

    @property
    def conformer_weight(self) -> float:
        """
        Weight used to choose between sites of one metal position.
        """
        return self._conformer_weight

    @conformer_weight.setter
    def conformer_weight(self, weight: float) -> None:
        self._conformer_weight = float(weight)

    @property
    def conformer_flags(self) -> tuple:
        """
        Flags attached to the site, e.g. ``("inconsistent-letters",)``.
        """
        return self._conformer_flags

    @conformer_flags.setter
    def conformer_flags(self, flags) -> None:
        self._conformer_flags = tuple(flags or ())

    @property
    def letter_weights(self) -> dict:
        """
        Weight of each letter in ``conformers``; used to choose one conformer, not written.
        """
        return self._letter_weights

    @letter_weights.setter
    def letter_weights(self, weights: dict) -> None:
        self._letter_weights = dict(weights)

    def elements(self):
        """
        Returns a sorted list of element names for all ligands and extra ligands.

        Returns:
            A sorted list of element names.
        """
        return sorted(
            [ligand.atom.element.name for ligand in self._ligands + self._extra_ligands]
        )

    def names(self):
        """
        Returns a sorted list of names for all ligands and extra ligands.

        Returns:
            A sorted list of  names.
        """
        return sorted(
            [ligand.atom.name for ligand in self._ligands + self._extra_ligands]
        )

    def symmetry_names(self):
        """
        Returns a sorted list of names with symmetries for all ligands and extra ligands.

        Returns:
            A sorted list of  names.
        """
        return sorted(
            [
                f"{ligand.name} {'(' + str(ligand.symmetry) + ')' if ligand.symmetry else ''}"
                for ligand in self._ligands + self._extra_ligands
            ]
        )

    def atoms(self):
        """
        Returns a list of element names for all ligands and extra ligands.

        Returns:
            A list of element names.
        """
        return [
            ligand.atom.element.name for ligand in self._ligands + self._extra_ligands
        ]
    
    def atom_names_with_symmetries(self):
        """
        Returns a list of names with symmetries for all ligands and extra ligands.

        Returns:
            A list of  names.
        """
        return [self._metal.name] + [
            f"{ligand.name} {'(' + str(ligand.symmetry) + ')' if ligand.symmetry else ''}"
            for ligand in self._ligands + self._extra_ligands
        ]
    
    def element_names(self):
        """
        Returns a list of names with symmetries for all ligands and extra ligands.

        Returns:
            A list of  names.
        """
        return [self._metal.atom.element.name] + [
            ligand.atom.element.name for ligand in self._ligands + self._extra_ligands
        ]

    def code(self):
        """
        Generates a code representation of the ligand.

        Returns:
            The code representation of the ligand.
        """
        return "".join([self._metal.atom.element.name] + self.elements())

    def name_code(self):
        """
        Returns the name code of the metal coordination structure.

        The name code is generated by concatenating the name of the metal with the names of all the atoms in the structure.

        Returns:
            str: The name code of the metal coordination structure.
        """
        return " ".join([self._metal.atom.name] + self.names())

    def name_code_with_symmetries(self):
        """
        Returns the name code of the metal coordination structure.

        The name code is generated by concatenating the name of the metal with the names of all the atoms in the structure.

        Returns:
            str: The name code of the metal coordination structure.
        """

        return " ".join([self._metal.atom.name] + self.symmetry_names())

    def get_coord(self):
        """
        Returns the coordinates of the metal and ligand atoms.

        Returns:
            An array containing the coordinates of the metal and ligand atoms.
        """
        return np.array(
            [self._metal.pos.tolist()]
            + [ligand.pos.tolist() for ligand in self._ligands + self._extra_ligands]
        )

    def coordination(self):
        """
        Returns the coordination number of the metal.

        Returns:
            The coordination number.
        """
        return len(self._ligands) + len(self._extra_ligands)

    def contains(self, atom):
        """
        Checks if the ligand contains a specific atom.

        Args:
            atom (gemmi.IAtom): The atom to check.

        Returns:
            True if the ligand contains the atom, False otherwise.
        """
        return atom in [ligand.atom for ligand in self._ligands + self._extra_ligands]

    def filter_extra(self):
        """
        Filters out extra ligands that are too close to any ligand atom.
        """
        to_delete = []
        for i, atom1 in enumerate(self._extra_ligands):
            for atom2 in self._ligands:
                if distance(atom1, atom2) < 0.5:
                    to_delete.append(i)
                    break
        if to_delete:
            self._extra_ligands = [
                atom for i, atom in enumerate(self._extra_ligands) if i not in to_delete
            ]

    def filter_base(self):
        """
        Filters out ligands that are too far from the metal based on covalent distance coefficient.
        """
        to_delete = []
        for i, atom1 in enumerate(self._ligands):
            if self._cov_dist_coeff(atom1) > 2:
                to_delete.append(i)

        if to_delete:
            self._ligands = [
                atom for i, atom in enumerate(self._ligands) if i not in to_delete
            ]

    def _donor_neighbours(self, donors: list) -> dict:
        """
        Builds the donor-donor adjacency: two donors are joined when they are directly
        bonded. Connectivity comes from the CIF bonds when they are available and from
        interatomic distances otherwise.

        Args:
            donors (list): The donor atoms, indexed as given.

        Returns:
            A dict mapping a donor index to the set of indices it is bonded to.
        """
        neighbours = {i: set() for i in range(len(donors))}
        for i, atom1 in enumerate(donors):
            for j in range(i + 1, len(donors)):
                atom2 = donors[j]
                if self._nonmetal_bonds:
                    # CIF bonds are keyed by atom name only; restrict them to one
                    # crystal copy so names never join across symmetry mates.
                    connected = same_crystal_copy(
                        atom1, atom2
                    ) and atom2.atom.name in self._nonmetal_bonds.get(
                        atom1.atom.name, []
                    )
                else:
                    connected = are_donors_bonded(atom1, atom2)
                if connected:
                    neighbours[i].add(j)
                    neighbours[j].add(i)
        return neighbours

    def filter_apex_donors(self, include_base: bool = True) -> list:
        """
        Drops the apex of a chelating group from the coordination sphere.

        For a connected donor group of exactly three atoms A-C-B the central atom C is
        reclassified as a non-donor when all three conditions hold: the central angle
        exceeds APEX_ANGLE_CUT, the metal lies in the plane of A, C, B (out-of-plane tilt
        below APEX_PLANE_CUT), and C is farther from the metal than both edges. The last
        condition is what separates a chelate apex, which points away from the metal, from
        a real donor, which the metal is bonded to and which is therefore the closest of
        the three.

        Args:
            include_base (bool, optional): If False, only extra ligands may be removed --
                used when the donor set is prescribed by a monomer file. Default is True.

        Returns:
            A list of (atom, angle, tilt) tuples for the removed atoms.
        """
        donors = self._ligands + self._extra_ligands
        if len(donors) < 3:
            return []

        neighbours = self._donor_neighbours(donors)
        removed = []
        for component in connected_components(neighbours):
            if len(component) != 3:
                continue

            centrals = [i for i in component if len(neighbours[i]) == 2]
            if len(centrals) != 1:
                # A triangle has no unambiguous centre.
                continue

            central = donors[centrals[0]]
            # Symmetry-copy apexes are handled like asymmetric-unit ones: all three
            # atoms come from one copy (are_donors_bonded), so the geometry is valid.
            if not include_base and central in self._ligands:
                continue

            edge1, edge2 = [donors[i] for i in component if i != centrals[0]]
            central_angle = angle(edge1, central, edge2)
            if central_angle <= APEX_ANGLE_CUT or central_angle >= APEX_MAX_ANGLE:
                continue

            # Written as `not tilt < cut` on purpose: a degenerate plane gives NaN, and
            # NaN must keep the atom rather than fall through the comparison.
            tilt = out_of_plane_tilt(edge1, central, edge2, self._metal)
            if not tilt < APEX_PLANE_CUT:
                continue

            central_distance = distance(self._metal, central)
            if central_distance <= distance(
                self._metal, edge1
            ) or central_distance <= distance(self._metal, edge2):
                continue

            Logger().info(
                f"Atom {central.atom.name} in {central.chain.name} - "
                f"{central.residue.name} - {central.residue.seqid.num} is not a donor of "
                f"{self}: it is the apex of a chelating group "
                f"{edge1.atom.name} - {central.atom.name} - {edge2.atom.name} "
                f"(angle {central_angle:.1f}, metal out-of-plane tilt {tilt:.1f}, "
                f"distance {central_distance:.2f} greater than both "
                f"{distance(self._metal, edge1):.2f} and "
                f"{distance(self._metal, edge2):.2f})"
            )
            removed.append((central, central_angle, tilt))

        if removed:
            removed_atoms = [atom for atom, _, _ in removed]
            self._ligands = [l for l in self._ligands if l not in removed_atoms]
            self._extra_ligands = [
                l for l in self._extra_ligands if l not in removed_atoms
            ]

        return removed

    def mean_occ(self):
        """
        Calculates the mean occupancy of the metal and ligand atoms.

        Returns:
            The mean occupancy.
        """
        return np.mean(
            [self._metal.atom.occ]
            + [ligand.atom.occ for ligand in self._ligands + self._extra_ligands]
        )

    def mean_b(self):
        """
        Calculates the mean B-factor of the metal and ligand atoms.

        Returns:
            The mean B-factor.
        """
        return np.mean(
            [self._metal.atom.b_iso]
            + [ligand.atom.b_iso for ligand in self._ligands + self._extra_ligands]
        )

    def __str__(self) -> str:
        return f"{self._metal.atom.name} - {self.chain.name} - {self.residue.name} - {self.residue.seqid.num}"

    def __repr__(self) -> str:
        ligands = " ".join([ligand.atom.name for ligand in self._ligands])
        extra_ligands = " ".join([ligand.atom.name for ligand in self._extra_ligands])
        return f"{self._metal.atom.name} - {self.chain.name} - {self.chain.name} - {self.residue.seqid.num} - {ligands} - {extra_ligands}"


class MetalBond:
    """
    Represents a bond between two metal atoms, providing functionalities
    to compute bond length and other related properties.

    Attributes:
        _metal1 (IAtom): The first metal atom.
        _metal2 (IAtom): The second metal atom.
    """

    def __init__(self, metal1: IAtom, metal2: IAtom):
        if not metal1.atom.element.is_metal or not metal2.atom.element.is_metal:
            raise ValueError("Both atoms must be metals.")
        self._metal1 = metal1
        self._metal2 = metal2

    @property
    def metal1(self) -> IAtom:
        """
        Returns the first metal atom associated with the structure.

        Returns:
            IAtom: The metal atom stored as _metal1.
        """
        return self._metal1

    @property
    def metal2(self) -> IAtom:
        """
        Returns the second metal atom of the structure.

        This method retrieves the metal atom represented by the internal attribute
        associated with the second metal coordination site, which is expected to be of type IAtom.

        :return: An instance of IAtom representing the second metal atom.
        :rtype: IAtom
        """
        return self._metal2

    def bond_length(self) -> float:
        """
        Calculates the bond length between the two metal atoms.

        Returns:
            float: The Euclidean distance between the two metal atoms.
        """
        return distance(self._metal1, self._metal2)

    def is_same_locant(self) -> bool:
        """
        Determines whether the locants of the two metal atoms are identical.
        The function compares the residue names, sequence identifier numbers, chain names, and symmetry attributes
        of the two metal atoms. If all of these properties match, the function returns True; otherwise, it returns False.
        Returns:
            bool: True if both metal atoms share the same residue name, sequence identifier number, chain name,
                    and symmetry attribute, indicating they are located at the same locant;
                    False otherwise.
        """

        if self._metal1.is_same_locant(self._metal2):
            return True
        return False


class MetalBondRegistry:
    """
    Registry of metal-metal bonds.

    When adding a new bond, it checks if a similar bond already exists.
    Two bonds are considered the same if they connect the same metal atoms,
    regardless of their order.
    """

    def __init__(self):
        self._bonds: list[MetalBond] = []

    def add_bond(self, bond: MetalBond) -> None:
        """
        Adds a metal bond to the registry if it does not already exist.

        Args:
            bond (MetalBond): The new metal bond to add.
        """
        for existing in self._bonds:
            if (
                existing.metal1.name == bond.metal1.name
                and existing.metal2.name == bond.metal2.name
                and existing.metal1.is_same_locant(bond.metal1)
                and existing.metal2.is_same_locant(bond.metal2)
            ):
                return

            if (
                existing.metal1.name == bond.metal2.name
                and existing.metal2.name == bond.metal1.name
                and existing.metal1.is_same_locant(bond.metal2)
                and existing.metal2.is_same_locant(bond.metal1)
            ):
                return

        self._bonds.append(bond)

    def get_bonds(self) -> list[MetalBond]:
        """
        Returns:
            list: The list of metal-metal bonds.
        """
        return self._bonds

    def __iter__(self):
        return iter(self._bonds)

    def __len__(self):
        return len(self._bonds)


def angle(atom1: IAtom, atom2: IAtom, atom3: IAtom):
    """
    Calculates the angle between three atoms.

    Args:
        atom1 (IAtom): The first atom.
        atom2 (IAtom): The second atom.
        atom3 (IAtom): The third atom.

    Returns:
        The angle in degrees between the three atoms.
    """
    vec1 = atom1.pos - atom2.pos
    vec2 = atom3.pos - atom2.pos
    cosine_angle = vec1.dot(vec2) / (
        np.linalg.norm([vec1.x, vec1.y, vec1.z])
        * np.linalg.norm([vec2.x, vec2.y, vec2.z])
    )
    return np.degrees(np.arccos(cosine_angle))


def distance(atom1: IAtom, atom2: IAtom) -> float:
    """
    Calculates the Euclidean distance between two atoms.

    Args:
        atom1 (IAtom): The first atom.
        atom2 (IAtom): The second atom.

    Returns:
        The Euclidean distance between the two atoms.
    """
    return np.sqrt((atom1.pos - atom2.pos).dot(atom1.pos - atom2.pos))


def out_of_plane_tilt(
    atom1: IAtom, atom2: IAtom, atom3: IAtom, point: IAtom
) -> float:
    """
    Calculates how far out of the plane through three atoms a fourth atom sits.

    Args:
        atom1 (IAtom): The first atom of the plane.
        atom2 (IAtom): The second atom of the plane, used as the origin.
        atom3 (IAtom): The third atom of the plane.
        point (IAtom): The atom whose tilt is measured.

    Returns:
        The tilt in degrees, or NaN when the plane or the direction is degenerate.
    """
    vec1 = atom1.pos - atom2.pos
    vec2 = atom3.pos - atom2.pos
    normal = np.cross([vec1.x, vec1.y, vec1.z], [vec2.x, vec2.y, vec2.z])
    normal_length = np.linalg.norm(normal)
    if normal_length < 1e-9:
        return float("nan")

    vec = point.pos - atom2.pos
    vec = np.array([vec.x, vec.y, vec.z])
    length = np.linalg.norm(vec)
    if length < 1e-9:
        return float("nan")

    sine = abs(vec.dot(normal / normal_length)) / length
    return float(np.degrees(np.arcsin(np.clip(sine, 0.0, 1.0))))


def altloc_code(atom: IAtom) -> str:
    """
    Returns the normalised alternative location code of an atom ("" when unset).

    Args:
        atom (IAtom): The atom.

    Returns:
        The altloc code without the placeholders used by gemmi and mmCIF.
    """
    return clean_altloc(atom.atom.altloc)


def same_residue(atom1, atom2, compare_name: bool = True) -> bool:
    """
    Checks whether two atoms belong to the same residue: same chain, sequence number and
    insertion code, and, when ``compare_name`` is set, the same residue name.

    Args:
        atom1: An object with ``chain`` and ``residue`` (an IAtom or a gemmi CRA).
        atom2: An object with ``chain`` and ``residue`` (an IAtom or a gemmi CRA).
        compare_name (bool): Whether the residue names must match too.

    Returns:
        bool: True if both atoms belong to the same residue.
    """
    return (
        atom1.chain.name == atom2.chain.name
        and atom1.residue.seqid.num == atom2.residue.seqid.num
        and clean_icode(atom1.residue.seqid.icode)
        == clean_icode(atom2.residue.seqid.icode)
        and (not compare_name or atom1.residue.name == atom2.residue.name)
    )


def _residue_identity(atom: IAtom) -> tuple:
    """The (chain, sequence number, insertion code, residue name) of an atom."""
    return (
        atom.chain.name,
        atom.residue.seqid.num,
        clean_icode(atom.residue.seqid.icode),
        atom.residue.name,
    )


def cif_names_from_one_residue(ligands) -> bool:
    """
    Checks that no atom name among the ligands comes from two different residues.
    Altloc copies of one atom (O1.A, O1.B) share their residue and are allowed.
    """
    residues_by_name = {}
    for l in ligands:
        residues_by_name.setdefault(l.atom.name, set()).add(_residue_identity(l))
    return all(len(r) == 1 for r in residues_by_name.values())


def same_crystal_copy(atom1: IAtom, atom2: IAtom) -> bool:
    """
    Checks whether two atoms come from the same crystal copy, i.e. the same symmetry
    image and lattice translation. Only atoms of one copy can be covalently bonded.
    """
    return (atom1.symmetry, atom1.symmetry_operator) == (
        atom2.symmetry,
        atom2.symmetry_operator,
    )


def are_donors_bonded(atom1: IAtom, atom2: IAtom) -> bool:
    """
    Checks whether two donor atoms are directly bonded, using the same covalent criterion
    as the ligand connectivity graph in grouping.

    Atoms from different crystal copies (symmetry image or lattice translation) and atoms
    of different alternative locations are never joined, and atoms closer than
    APEX_MIN_SEPARATION are treated as overlapping copies rather than as a bond. Two
    atoms of the same symmetry copy are treated exactly like atoms of the asymmetric
    unit (their positions are both the transformed ones, next to the metal).

    Args:
        atom1 (IAtom): The first atom.
        atom2 (IAtom): The second atom.

    Returns:
        True when the two atoms are bonded.
    """
    if not same_crystal_copy(atom1, atom2):
        return False

    if altloc_code(atom1) != altloc_code(atom2):
        return False

    separation = distance(atom1, atom2)
    if separation < APEX_MIN_SEPARATION:
        return False

    return separation <= APEX_BOND_SCALE * (
        gemmi.Element(atom1.atom.element.name).covalent_r
        + gemmi.Element(atom2.atom.element.name).covalent_r
    )


def connected_components(neighbours: dict) -> list:
    """
    Splits an adjacency mapping into connected components.

    Args:
        neighbours (dict): A mapping of node to the set of nodes it is connected to.

    Returns:
        A list of components, each a sorted list of nodes.
    """
    seen = set()
    components = []
    for start in neighbours:
        if start in seen:
            continue

        seen.add(start)
        stack = [start]
        component = []
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbour in neighbours[node]:
                if neighbour not in seen:
                    seen.add(neighbour)
                    stack.append(neighbour)
        components.append(sorted(component))
    return components


class CifConsistencyError(ValueError):
    """The donors found in the model do not match the metal bonds of the monomer file."""


@dataclass(frozen=True)
class _DonorParams:
    """
    The donor-search parameters of get_ligands(), built once from Config().

    Attributes:
        scale (float): Distance scale of the --simple filtering.
        alpha (float): Outer bound of the donor shell, in units of r_m + r_i.
        alpha1 (float): Inner bound; atoms closer than this are always donors.
        beta1 (tuple): Bounds used by the angular pruning, from the largest down.
        angle1 (float): Smallest allowed donor-metal-donor angle, in degrees.
        metal_scale (float): Distance scale of metal-metal bonds.
        simple (bool): Whether to use the --simple distance-based filtering.
        max_coordination_number (int): The --coordination limit, or None.
    """

    scale: float
    alpha: float
    alpha1: float
    beta1: tuple
    angle1: float
    metal_scale: float
    simple: bool
    max_coordination_number: Optional[int]

    @classmethod
    def from_config(cls) -> "_DonorParams":
        """Build the parameters from the current Config()."""
        config = Config()
        alpha = config.distance_threshold + 1
        beta1 = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0]
        alpha1 = 1.1

        alpha = np.floor(alpha * 10) / 10
        if alpha1 > alpha - 0.1:
            alpha1 = np.round(alpha - 0.2, 1)
        beta1 = tuple(b for b in beta1 if b < alpha and b > alpha1)

        return cls(
            scale=config.scale(),
            alpha=alpha,
            alpha1=alpha1,
            beta1=beta1,
            angle1=60,
            metal_scale=config.metal_scale(),
            simple=config.simple,
            max_coordination_number=config.max_coordination_number,
        )


def _covalent_radius(element) -> float:
    """The covalent radius of an element given by name."""
    return gemmi.Element(element).covalent_r


def _bond_length(atom1: IAtom, atom2: IAtom) -> float:
    """The sum of the covalent radii of two atoms."""
    return _covalent_radius(atom1.atom.element.name) + _covalent_radius(
        atom2.atom.element.name
    )


def _prune_by_angle(center, n0, n1, beta_c, params: _DonorParams):
    """
    Removes from n1 the atoms that make too small an angle at the metal with another
    neighbour, starting with the farthest atom of the tightest pair, as long as its
    distance coefficient is above beta_c.

    Args:
        center (IAtom): The metal atom.
        n0 (list): Neighbours that are always kept.
        n1 (list): Neighbours that may be removed; changed in place.
        beta_c (float): The distance coefficient above which an atom may be removed.
        params (_DonorParams): The donor-search parameters.

    Returns:
        The pair (n0, n1).
    """
    if not n1:
        return n0, n1

    while True:
        l_n1 = len(n1)
        angles = [
            (angle(a1, center, a2), a1, a2)
            for a1 in n1 + n0
            for a2 in n1 + n0
            if a1 != a2
        ]

        if all(a > params.angle1 for a, _, _ in angles):
            return n0, n1

        angles = list(filter(lambda x: (x[1] in n1) or (x[2] in n1), angles))
        _, min_a1, min_a2 = min(angles, key=lambda x: x[0])

        coef_i = distance(center, min_a1) / _bond_length(center, min_a1)
        coef_j = distance(center, min_a2) / _bond_length(center, min_a2)
        max_coef_atom = min_a1 if coef_i > coef_j else min_a2

        if max_coef_atom in n1 and max(coef_i, coef_j) > beta_c:
            n1.remove(max_coef_atom)

        if len(n1) == l_n1:
            return n0, n1

        if not n1:
            return n0, n1


def _metal_atoms(st, ligand):
    """Yields (chain, residue, atom) for every metal atom of the residues named ligand."""
    for chain in st[0]:
        for residue in chain:
            if residue.name != ligand:
                continue

            for atom in residue:
                if atom.element.is_metal:
                    yield chain, residue, atom


def _register_metal_bonds(
    metal: IAtom, marks, st, metal_metal_bonds, registry, params: _DonorParams
) -> None:
    """
    Adds to the registry the bonds between the metal and the other metals among its
    neighbour marks: the bonds prescribed by metal_metal_bonds when given, otherwise
    every metal within the scaled covalent distance.
    """
    metal_name = metal.atom.name
    metal_marks = [
        k for k in marks if k.image_idx == 0 and k.to_cra(st[0]).atom.element.is_metal
    ]
    for mark in metal_marks:
        cra = mark.to_cra(st[0])
        if cra.atom.name == metal_name:
            continue

        metal2 = Atom(cra.atom, cra.residue, cra.chain, None, st)
        if metal_metal_bonds is not None:
            if metal.is_same_locant(metal2) and metal2.atom.name in (
                metal_metal_bonds.get(metal_name, [])
            ):
                registry.add_bond(MetalBond(metal, metal2))
        elif distance(metal, metal2) <= _bond_length(metal, metal2) * params.metal_scale:
            registry.add_bond(MetalBond(metal, metal2))


def _site_marks(marks, atom, st, bonds) -> list:
    """
    The non-metal marks of a site. Symmetry-image marks are kept only without CIF bonds,
    and an image is dropped when an asymmetric-unit copy of the same atom already
    accounts for the metal occupancy.
    """
    marks1 = [
        k for k in marks if k.image_idx == 0 and not k.to_cra(st[0]).atom.element.is_metal
    ]
    marks2 = [
        k for k in marks if k.image_idx != 0 and not k.to_cra(st[0]).atom.element.is_metal
    ]
    if not bonds:
        for mark2 in marks2:
            cra2 = mark2.to_cra(st[0])
            if cra2.atom.occ + atom.occ > 1:
                marks1.append(mark2)
                continue
            for mark1 in marks1:
                cra1 = mark1.to_cra(st[0])
                if (
                    cra1.atom.name == cra2.atom.name
                    and same_residue(cra1, cra2, compare_name=False)
                    and cra1.atom.occ + cra2.atom.occ > atom.occ
                ):
                    break
            else:
                marks1.append(mark2)
    return marks1


def _add_simple_donors(
    ligand_obj: Ligand, metal: IAtom, marks, st, bonds, metal_bonds, params: _DonorParams
) -> None:
    """The --simple filtering: every atom within the scaled covalent distance."""
    atom = metal.atom
    for mark in marks:
        cra = mark.to_cra(st[0])
        if cra.atom.element.is_metal:
            continue

        l = Atom(cra.atom, cra.residue, cra.chain, mark, st, atom)
        within = distance(metal, l) <= _bond_length(metal, l) * params.scale
        if bonds:
            if same_residue(l, metal) and l.symmetry == 0:
                if cra.atom.name in metal_bonds:
                    ligand_obj.add_ligand(l)
            elif within:
                ligand_obj.add_extra_ligand(l)
        elif within:
            if same_residue(l, metal):
                ligand_obj.add_ligand(l)
            else:
                ligand_obj.add_extra_ligand(l)


def _add_default_donors(
    ligand_obj: Ligand,
    metal: IAtom,
    chain,
    residue,
    marks,
    st,
    bonds,
    metal_bonds,
    params: _DonorParams,
) -> None:
    """The default filtering: the donor shell, then the angular pruning."""
    atom = metal.atom
    k = len(params.beta1) - 1
    # Step 1: Select all atoms for which d(m, i) < alpha * (r_m + r_i). Denote this set as n1.

    neighbour_atoms = []
    for mark in marks:
        cra = mark.to_cra(st[0])
        neighbour_atoms.append(Atom(cra.atom, cra.residue, cra.chain, mark, st, atom))

    ligand_atoms = []
    if bonds:
        ligand_atoms = [
            a
            for a in neighbour_atoms
            if a.atom.name in metal_bonds and same_residue(a, metal) and a.symmetry == 0
        ]
        neighbour_atoms = [
            a
            for a in neighbour_atoms
            if a not in ligand_atoms and not same_residue(a, metal) and a.symmetry == 0
        ]

    n1 = [
        neighbour_atom
        for neighbour_atom in neighbour_atoms
        if not neighbour_atom.atom.element.is_metal
        and distance(metal, neighbour_atom)
        < _bond_length(metal, neighbour_atom) * params.alpha
        and distance(metal, neighbour_atom)
        > _bond_length(metal, neighbour_atom) * params.alpha1
    ]

    # Step 2: Select all atoms for which d(m, i) <= alpha1 * (r_m + r_i). Denote this set n0.
    n0 = [
        neighbour_atom
        for neighbour_atom in neighbour_atoms
        if not neighbour_atom.atom.element.is_metal
        and distance(metal, neighbour_atom)
        <= _bond_length(metal, neighbour_atom) * params.alpha1
    ] + ligand_atoms

    # Step 3: Remove atoms in n0 from n1
    n1 = [a for a in n1 if a not in n0]

    # Step 4-9: Apply the logic iteratively
    beta_c = params.beta1[k]
    while k >= 0:
        n0, n1 = _prune_by_angle(ligand_obj.metal, n0, n1, beta_c, params)
        k -= 1
        beta_c = params.beta1[k]

    n0.extend(n1)

    # Add atoms to ligand_obj
    neighbour_atoms = neighbour_atoms + ligand_atoms
    for a in n0:
        idx = [i for i, x in enumerate(neighbour_atoms) if x == a][0]
        mark = marks[idx]
        if mark.image_idx:
            Logger().info(
                f"This atom {a.atom.name} in {chain.name} - {residue.name} - {residue.seqid.num} come from symmetry copy {mark.image_idx}"
            )

        if same_residue(a, metal):
            ligand_obj.add_ligand(a)

        else:
            ligand_obj.add_extra_ligand(a)


def _build_site(metal: IAtom, chain, residue, marks, st, bonds, params: _DonorParams) -> Ligand:
    """
    Builds one metal site from the neighbour marks of the metal: symmetry-image
    deduplication, simple or default donor filtering, filter_extra, the --coordination
    trim, the CIF consistency check and the apex filter.

    Args:
        metal (IAtom): The metal atom.
        chain (gemmi.Chain): The chain of the metal.
        residue (gemmi.Residue): The residue of the metal.
        marks (list): The neighbour marks of the metal.
        st (gemmi.Structure): The structure.
        bonds (dict): Metal-ligand bonds from the monomer file; empty when not given.
        params (_DonorParams): The donor-search parameters.

    Returns:
        Ligand: The metal site.

    Raises:
        CifConsistencyError: When the donors do not match the monomer file bonds.
    """
    metal_name = metal.atom.name
    metal_bonds = set(bonds.get(metal_name, []))
    ligand_obj = Ligand(metal)
    metal_altloc = altloc_code(metal)
    if metal_altloc:
        ligand_obj.conformers = (metal_altloc,)
        ligand_obj.letter_weights = {metal_altloc: ligand_obj.conformer_weight}

    marks = _site_marks(marks, metal.atom, st, bonds)
    if params.simple:
        _add_simple_donors(ligand_obj, metal, marks, st, bonds, metal_bonds, params)
    else:
        _add_default_donors(
            ligand_obj, metal, chain, residue, marks, st, bonds, metal_bonds, params
        )

    # ligand_obj.filter_base()
    ligand_obj.filter_extra()

    if (
        params.max_coordination_number
        and ligand_obj.coordination() > params.max_coordination_number
    ):
        ligand_obj = ligand_obj.clean_the_farthest(
            free=bool(bonds),
            n=ligand_obj.coordination() - params.max_coordination_number,
        )

    if bonds and (
        set(metal_bonds) != set([l.atom.name for l in ligand_obj.ligands])
        or not cif_names_from_one_residue(ligand_obj.ligands)
    ):
        raise CifConsistencyError(
            f"There is inconsistency between ligand(s) in the PDB and monomer file. Metal {metal_name} in {chain.name} - {residue.name} - {residue.seqid.num} has different number of neighbours than expected. Expected: {sorted(bonds.get(metal_name, []))}, found: {sorted([l.atom.name for l in ligand_obj.ligands])}"
        )

    # The apex filter is the last one: it needs the final donor set, and it
    # must not contradict the donors prescribed by a monomer file.
    ligand_obj.filter_apex_donors(include_base=not bonds)
    return ligand_obj


def _donor_candidates(metal: IAtom, marks, st, bonds, params: _DonorParams) -> list:
    """
    The marks of the atoms that may become donors of the metal: the non-metal atoms inside
    the donor shell and, with CIF bonds, the atoms of the metal's own residue prescribed by
    the monomer file, at any distance. With CIF bonds, the other atoms of that residue and
    all symmetry images are never donors, so they are not candidates either.

    Args:
        metal (IAtom): The metal atom.
        marks (list): The neighbour marks of the metal.
        st (gemmi.Structure): The structure.
        bonds (dict): Metal-ligand bonds from the monomer file; empty when not given.
        params (_DonorParams): The donor-search parameters.

    Returns:
        list: The candidate marks.
    """
    metal_bonds = set(bonds.get(metal.atom.name, []))
    candidates = []
    for mark in marks:
        cra = mark.to_cra(st[0])
        if cra.atom.element.is_metal:
            continue

        if bonds:
            if mark.image_idx != 0:
                continue
            if same_residue(cra, metal):
                if cra.atom.name in metal_bonds:
                    candidates.append(mark)
                continue

        # Distances go through Atom: mark.pos may be in another crystal frame.
        l = Atom(cra.atom, cra.residue, cra.chain, mark, st, metal.atom)
        dist, bond_length = distance(metal, l), _bond_length(metal, l)
        if (
            dist <= bond_length * params.scale
            if params.simple
            else dist < bond_length * params.alpha
        ):
            candidates.append(mark)
    return candidates


def _collapse_sites(sites: list, letters: tuple, metal_occupancy: float) -> list:
    """
    Merges the conformer sites of one metal that have the same donors. A merged site has
    the letters of its members and the sum of their weights. When one site covers every
    planned letter, the donors do not depend on the conformer: the site is unsplit.

    Args:
        sites (list): The conformer sites, one letter each.
        letters (tuple): All the letters the metal was split into.
        metal_occupancy (float): The occupancy of the metal, the weight of an unsplit site.

    Returns:
        list: The distinct sites, in letter order.
    """
    groups = {}
    for site in sites:
        key = frozenset(donor_key(l) for l in site.all_ligands)
        groups.setdefault(key, []).append(site)

    collapsed = []
    for group in groups.values():
        site = group[0]
        site.letter_weights = {s.conformers[0]: s.conformer_weight for s in group}
        site.conformers = site.letter_weights
        site.conformer_weight = sum(site.letter_weights.values())
        if site.conformers == tuple(letters):
            site.conformers = ()
            site.conformer_weight = metal_occupancy
        collapsed.append(site)
    return collapsed


def _build_sites(
    metal: IAtom, chain, residue, marks, ns, max_dist, st, bonds, params: _DonorParams
) -> list:
    """
    Builds the sites of one metal atom. A metal without its own altloc gets one site per
    distinct altloc conformer of its donor candidates; otherwise it gets a single site
    built from all its marks.

    Args:
        metal (IAtom): The metal atom.
        chain (gemmi.Chain): The chain of the metal.
        residue (gemmi.Residue): The residue of the metal.
        marks (list): The neighbour marks of the metal.
        ns (gemmi.NeighborSearch): The neighbour search of the model.
        max_dist (float): The radius of the neighbour search.
        st (gemmi.Structure): The structure.
        bonds (dict): Metal-ligand bonds from the monomer file; empty when not given.
        params (_DonorParams): The donor-search parameters.

    Returns:
        list: The sites of the metal.

    Raises:
        CifConsistencyError: When no conformer matches the monomer file bonds.
    """
    plan = ConformerPlan()
    if not altloc_code(metal):
        # a metal without altloc sees every altloc, so marks hold all copies
        plan = plan_conformers(
            _donor_candidates(metal, marks, st, bonds, params), marks, st[0]
        )

    if not plan.letters or plan.inconsistent:
        site = _build_site(metal, chain, residue, marks, st, bonds, params)
        if plan.inconsistent:
            site.conformer_flags = (INCONSISTENT_LETTERS,)
            Logger().warning(
                f"{site}: the altloc labels {', '.join(plan.letters)} of the neighbours are not consistent; the site is not split"
            )
        return [site]

    sites, errors = [], []
    for letter in plan.letters:
        # atoms without altloc and those of this conformer
        letter_marks = ns.find_atoms(
            metal.atom.pos, letter, min_dist=0.1, radius=max_dist
        )
        try:
            site = _build_site(metal, chain, residue, letter_marks, st, bonds, params)
        except CifConsistencyError as exc:
            Logger().warning(f"Conformer {letter} is skipped. {exc}")
            errors.append(exc)
            continue
        site.conformers = (letter,)
        site.conformer_weight = plan.weights[letter]
        sites.append(site)

    if not sites:
        raise errors[0]
    return _collapse_sites(sites, plan.letters, metal.atom.occ)


def _warn_left_out(choice, sites: list) -> None:
    """Warns about the conformers of one residue that have a site which is not written."""
    written = list(choice.sites.values())
    left_out = {l for s in sites if s not in written for l in site_letters(s)}
    left_out -= set(choice.letters)
    if not left_out:
        return

    site = sites[0]
    used = "+".join(choice.letters) or "blank"
    others = ", ".join(letter or "blank" for letter in sorted(left_out))
    message = f"{site.chain.name} - {site.residue.name} - {site.residue.seqid}: conformer {used} is used, {others} left out."
    for s in written:
        if s.conformers and not set(choice.letters) & set(s.conformers):
            message += f" {s.metal.name} keeps conformer {'+'.join(s.conformers)}."
    Logger().warning(
        f"{message} The stats command writes every conformer with --conformers auto."
    )


def _first_accepted(choices: list, sites: list, accepts):
    """
    The first choice whose sites are all accepted, or the first one if there is none. A
    position without any accepted site is ignored.
    """
    accepts = lru_cache(maxsize=None)(accepts)
    positions = {}
    for site in sites:
        positions.setdefault(metal_position(site), []).append(site)

    def fits(position, site):
        others = [s for s in positions[position] if s is not site]
        return not others or accepts(site) or not any(map(accepts, others))

    for choice in choices:
        if all(fits(position, site) for position, site in choice.sites.items()):
            return choice
    return choices[0]


def _select_conformers(structures: list, accepts=None) -> list:
    """
    Keeps one site per metal position. The conformer is chosen per residue, so that its
    metals are in the same state: the best one of rank_choices() or, with ``accepts``, the
    best one whose sites are accepted.
    """
    residues = {}
    for structure in structures:
        residues.setdefault(metal_position(structure)[:3], []).append(structure)

    selected = []
    for sites in residues.values():
        choices = rank_choices(sites)
        choice = choices[0]
        if accepts and len(choices) > 1:
            choice = _first_accepted(choices, sites, accepts)
        _warn_left_out(choice, sites)
        selected.extend(choice.sites.values())
    return selected


def _select_best(structures: list) -> list:
    """
    Keeps one site per metal name: between the residues, the site with the highest mean
    occupancy wins, then the one with the lowest mean B.
    """
    best_structures = []
    metals = np.unique([structure.metal.atom.name for structure in structures]).tolist()

    for metal_name in metals:
        metal_stuctures = [s for s in structures if metal_name == s.metal.name]
        b_vlaues = [metal.mean_b() for metal in metal_stuctures]
        occ_values = [metal.mean_occ() for metal in metal_stuctures]
        best_occ = np.max(occ_values)
        best_structures.append(
            metal_stuctures[np.argmin(np.where(occ_values == best_occ, b_vlaues, np.inf))]
        )
    return best_structures


def get_ligands(
    st,
    ligand,
    bonds=None,
    metal_metal_bonds=None,
    max_dist=10,
    only_best=False,
    accepts=None,
) -> Tuple[list[Ligand], MetalBondRegistry]:
    """
    Retrieves ligands associated with a metal in a structure: every conformer site with
    --conformers auto, otherwise (and with only_best) one site per metal position.

    Args:
        st (gemmi.Structure): The structure.
        ligand (str): The name of the ligand.
        bonds (dict): Dictionary of metal-ligand bond information.
        metal_metal_bonds (dict): Metal-metal bonds from the monomer file, or None.
        max_dist (float): The maximum distance for ligand searching.
        only_best (bool): Whether to return only the best ligand structures.
        accepts (callable): Optional test of a site, used to choose between the conformers
            of a residue (a forced class).

    Returns:
        A list of Ligand objects representing the ligands associated with the metal.

    Raises:
        CifConsistencyError: When no altloc copy of a metal matches the monomer file bonds.
    """
    params = _DonorParams.from_config()

    if st is None:
        return None

    ns = gemmi.NeighborSearch(st[0], st.cell, 5).populate(include_h=False)
    structures = []
    failed = []  # (metal, error) of the copies that do not match the monomer file
    metal_metals = MetalBondRegistry()

    if not bonds:
        bonds = {}

    for chain, residue, atom in _metal_atoms(st, ligand):
        metal = Atom(atom, residue, chain, None, st)
        marks = ns.find_neighbors(atom, min_dist=0.1, max_dist=max_dist)
        _register_metal_bonds(metal, marks, st, metal_metal_bonds, metal_metals, params)
        try:
            structures.extend(
                _build_sites(metal, chain, residue, marks, ns, max_dist, st, bonds, params)
            )
        except CifConsistencyError as exc:
            failed.append((metal, exc))

    valid = {metal_position(s) for s in structures}
    for metal, error in failed:
        if metal_position(Ligand(metal)) not in valid:
            raise error
        Logger().warning(f"Altloc {altloc_code(metal) or 'blank'} of the metal is skipped. {error}")

    if only_best or Config().conformers == "off":
        structures = _select_conformers(structures, accepts)
    if only_best:
        structures = _select_best(structures)

    return structures, metal_metals


def is_float(value: str) -> bool:
    """
    Checks if the given string can be converted to a float.

    Args:
        value (str): The string to check.

    Returns:
        bool: True if the string can be converted to a float, False otherwise.
    """
    try:
        float(value)
        return True
    except ValueError:

        return False


def get_coord_sym(atoms: gemmi.cif.Table) -> list:
    """
    Retrieve the coordinate symbols from a CIF table.

    Args:
        atoms (gemmi.cif.Table): The CIF table containing atomic data.

    Returns:
        list: The coordinate symbols.
    """
    for coord_sym in COORDS:
        if coord_sym[0] in atoms and all(
            [
                is_float(x) & is_float(y) & is_float(z)
                for x, y, z in zip(
                    atoms[coord_sym[0]], atoms[coord_sym[1]], atoms[coord_sym[2]]
                )
            ]
        ):
            return coord_sym
    return None


def get_row(atoms: gemmi.cif.Table, metal: str):
    """
    Retrieve a specific row from a CIF table based on a metal identifier.

    Args:
        atoms (gemmi.cif.Table): The CIF table containing atomic data.
        metal (str): The identifier of the metal atom to search for.

    Returns:
        gemmi.cif.Row: The row corresponding to the specified metal atom, or None if not found.
    """

    coord_syms = get_coord_sym(atoms)
    if not coord_syms:
        raise ValueError("Could not find coordinates in the CIF file.")

    for atom, element, x, y, z in zip(
        atoms[ATOM_ID],
        atoms[TYPE_SYMBOL],
        atoms[coord_syms[0]],
        atoms[coord_syms[1]],
        atoms[coord_syms[2]],
    ):
        if atom == metal:
            return atom, element, float(x), float(y), float(z)


def create_atom(atoms, atom_name):
    """
    Create a gemmi.Atom object from the given atoms data and atom name.

    Args:
        atoms (list): A list of atom data.
        atom_name (str): The name of the atom to create.

    Returns:
        gemmi.Atom: A gemmi.Atom object with the specified properties.
    """

    name, element, x, y, z = get_row(atoms, atom_name)
    ligand = gemmi.Atom()
    ligand.name = name
    ligand.element = gemmi.Element(element)
    ligand.pos = gemmi.Position(x, y, z)
    ligand.occ = 1
    ligand.b_iso = 0
    ligand.altloc = "."
    return ligand


def get_ligands_from_cif(
    name: str,
    atoms: gemmi.cif.Table,
    bonds: dict,
    metal_metal_bonds: dict,
    nonmetal_bonds: dict = None,
) -> Tuple[list[Ligand], MetalBondRegistry]:
    """
    Extracts ligands from a CIF (Crystallographic Information File) and returns them as a list of Ligand objects.
    Args:
        name (str): The name of the residue.
        atoms (gemmi.cif.Table): A table containing atom information from the CIF file.
        bonds (dict): A dictionary where keys are metal atom names and values are lists of ligand atom names bonded to the metal.
    Returns:
        list[Ligand]: A list of Ligand objects representing the ligands bonded to the metals.
    """
    structures = []
    new_chain = gemmi.Chain("A")
    seq_id = gemmi.SeqId("1")
    residue = gemmi.Residue()
    residue.name = name
    residue.seqid = seq_id
    for metal_name, ligands in bonds.items():
        metal = create_atom(atoms, metal_name)
        ligand_obj = Ligand(CifAtom(metal, residue, new_chain))
        ligand_obj.nonmetal_bonds = nonmetal_bonds or {}
        for ligand_name in ligands:
            ligand = create_atom(atoms, ligand_name)
            ligand_obj.add_ligand(CifAtom(ligand, residue, new_chain))

        structures.append(ligand_obj)

    metal_pairs = MetalBondRegistry()
    for metal_name, metals in metal_metal_bonds.items():
        for metal2_name in metals:
            if metal_name == metal2_name:
                continue
            metal1 = create_atom(atoms, metal_name)
            metal2 = create_atom(atoms, metal2_name)
            metal_pairs.add_bond(
                MetalBond(
                    CifAtom(metal1, residue, new_chain),
                    CifAtom(metal2, residue, new_chain),
                )
            )
    return structures, metal_pairs
