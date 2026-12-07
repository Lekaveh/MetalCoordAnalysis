"""
Interactive 3D view of the metal sites as one self-contained HTML file.

The page is the template data/site_viewer.html (the viewer, without any external library) with the atoms
of the structure model and the records of the MetalCoord JSON embedded as data.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

import gemmi

from metalCoord.logging import Logger

TEMPLATE_PATH = Path(__file__).resolve().parents[1] / "data" / "site_viewer.html"
# Records from the MetalCoord JSON: an atom (metal, ligand atom or centroid of grouped atoms)
Atom = dict[str, Any]
# Colours of elements which are not shown in the default colour (carbon is set in the viewer)
ELEMENT_COLOURS = {
    "H": "e8e8e8", "D": "e8e8e8", "N": "4f74ff", "O": "ff4a3d", "F": "7fd858", "P": "ff8c1a", "S": "f2cf35",
    "Cl": "2fd83a", "Se": "ffa100", "Br": "b5483a", "I": "a040c0", "Na": "ab5cf2", "Mg": "6fd422", "Al": "bfa6a6",
    "Ca": "35c96b", "V": "a6a6ab", "Cr": "8a99c7", "Mn": "9c7ac7", "Fe": "e06633", "Co": "f090a0", "Ni": "50d050",
    "Cu": "d1873a", "Zn": "8f93d1", "Mo": "54b5b5", "Cd": "ffd98f", "W": "2194d6", "Pt": "c0c0d0", "Au": "ffd123",
    "Hg": "b8b8d0", "K": "8f40d4",
}  # fmt: skip
DEFAULT_COLOUR = "d27fd0"


def _clean(value: str | None) -> str:
    """Insertion code or altloc, "" if blank (it can be ".", "", "\\0" or null)."""
    return (value or "").strip(". \0")


class Scene:
    """Atoms of the structure model and of the symmetry copies of ligand residues, in a compact form for the viewer."""

    def __init__(self, st: gemmi.Structure) -> None:
        self.st = st
        self.elements: list[list[Any]] = []  # [symbol, colour, covalent radius, is metal]
        self.residues: list[list[str]] = []  # [chain, residue name, sequence number + icode, symmetry operator]
        self.atoms: list[list[Any]] = []  # [name, element, residue, altloc, x, y, z, occupancy, B]
        self._element_ids: dict[str, int] = {}
        self._lookup: dict[tuple[Any, ...], list[tuple[int, int]]] = {}  # -> (atom index, source residue index)
        self._sources: list[gemmi.Residue] = []
        self._copies: dict[tuple[Any, ...], dict[tuple[str, str], int]] = {}
        for chain in st[0]:
            for residue in chain:
                source = len(self._sources)
                self._sources.append(residue)
                seqid = (residue.seqid.num, _clean(residue.seqid.icode))
                res_id = self._add_residue(chain.name, residue, "")
                for atom in residue:
                    key = (chain.name, *seqid, residue.name, atom.name)
                    self._lookup.setdefault(key, []).append((self._add_atom(atom, res_id, atom.pos), source))

    def _add_residue(self, chain: str, residue: gemmi.Residue, operator: str) -> int:
        self.residues.append([chain, residue.name, f"{residue.seqid.num}{_clean(residue.seqid.icode)}", operator])
        return len(self.residues) - 1

    def _element(self, element: gemmi.Element) -> int:
        if element.name not in self._element_ids:
            self._element_ids[element.name] = len(self.elements)
            colour = "" if element.name == "C" else ELEMENT_COLOURS.get(element.name, DEFAULT_COLOUR)
            self.elements.append([element.name, colour, round(element.covalent_r, 2), int(element.is_metal)])
        return self._element_ids[element.name]

    def _add_atom(self, atom: gemmi.Atom, res_id: int, pos: gemmi.Position) -> int:
        self.atoms.append(
            [atom.name, self._element(atom.element), res_id, _clean(atom.altloc)]
            + [round(x, 3) for x in pos.tolist()]
            + [round(atom.occ, 2), round(atom.b_iso, 1)]
        )
        return len(self.atoms) - 1

    def position(self, index: int) -> gemmi.Position:
        return gemmi.Position(*self.atoms[index][4:7])

    def find(self, atom: Atom, metal: int | None = None) -> int | None:
        """Index of an atom described in the MetalCoord JSON, None if it is not in the model.
        An atom from a symmetry-related molecule is taken from the copy nearest to the metal atom;
        its whole residue is added to the scene."""
        key = (
            atom["chain"],
            int(atom["sequence"]),
            _clean(atom.get("icode")),
            atom["residue"],
            atom["metal"] if "metal" in atom else atom["name"],
        )
        candidates = self._lookup.get(key)
        if not candidates:
            return None
        altloc = _clean(atom.get("altloc"))
        matching = [c for c in candidates if self.atoms[c[0]][3] == altloc]
        if not matching and altloc:
            return None
        index, source = (matching or candidates)[0]
        image = atom.get("symmetry") or 0
        if not image or metal is None:
            return index
        return self._symmetry_copy(index, source, int(image), metal)

    def _symmetry_copy(self, index: int, source: int, image: int, metal: int) -> int | None:
        cell = self.st.cell
        if image > len(cell.images):
            return None
        shift = cell.find_nearest_pbc_image(self.position(metal), self.position(index), image).pbc_shift
        copy_key = (source, image, tuple(shift))
        if copy_key not in self._copies:
            # the same transformation is applied to all atoms so that the residue is not torn apart
            transform = cell.images[image - 1]
            operator = _operator_label(self.st, image, shift)
            residue = self._sources[source]
            res_id = self._add_residue(self.residues[source][0], residue, operator)
            copies = {}
            for a in residue:
                frac = transform.apply(cell.fractionalize(a.pos))
                moved = gemmi.Fractional(*(f + s for f, s in zip(frac.tolist(), shift)))
                copies[(a.name, _clean(a.altloc))] = self._add_atom(a, res_id, cell.orthogonalize(moved))
            self._copies[copy_key] = copies
        return self._copies[copy_key][(self.atoms[index][0], self.atoms[index][3])]


def _operator_label(st: gemmi.Structure, image: int, shift: Any) -> str:
    """Symmetry operator including the lattice translation, e.g. -y,x-y+1,z"""
    spacegroup = st.find_spacegroup()
    operations = list(spacegroup.operations()) if spacegroup else []
    if image >= len(operations):  # e.g. non-crystallographic symmetry
        return f"symmetry copy {image}"
    translation = ",".join(f"{axis}{s:+d}" for axis, s in zip("xyz", shift))
    return str(gemmi.Op(translation).combine(operations[image]).triplet())


def convert_site(scene: Scene, site: dict[str, Any]) -> dict[str, Any] | None:
    """Metal site for the viewer: atoms are replaced by their indices in the scene,
    centroids of grouped atoms by lists of indices. Returns None if the metal is not in the model."""
    name = f"{site['chain']}/{site['residue']} {site['sequence']}{_clean(site.get('icode'))}/{site['metal']}"
    metal = scene.find(site)
    if metal is None:
        Logger().warning(f"Metal {name} was not found in the structure model. The site is skipped.")
        return None
    missing: set[str] = set()

    def convert_atom(atom: Atom) -> int | dict[str, Any] | None:
        if atom.get("kind") == "centroid":
            members = [scene.find(m, metal) for m in atom["members"]]
            if None in members:
                missing.add(atom["name"])
                return None
            return {"name": atom["name"], "members": members}
        index = scene.find(atom, metal)
        if index is None:
            missing.add(f"{atom['chain']}/{atom['residue']} {atom['sequence']}/{atom['name']}")
        return index

    classes = []
    for ligand in site["ligands"]:
        distances = []
        for record in [r for k in ("base", "pdb", "grouped_base") for r in ligand.get(k) or []]:
            atom = convert_atom(record["ligand"])
            values, stds = record["distance"], record["std"]
            if not isinstance(values, list):
                values, stds = [values], [stds]
            # standard deviation 0 means that it is not known
            targets = [(v, s if math.isfinite(s) else 0.0) for v, s in zip(values, stds) if math.isfinite(v)]
            if atom is not None and targets:
                distances.append([atom, [t[0] for t in targets], [t[1] for t in targets]])
        angles = []
        for record in [r for k in ("angles", "grouped_angles") for r in ligand.get(k) or []]:
            atom1, atom2 = convert_atom(record["ligand1"]), convert_atom(record["ligand2"])
            if atom1 is not None and atom2 is not None and math.isfinite(record["angle"]):
                std = record["std"] if math.isfinite(record["std"]) else 0.0
                angles.append([atom1, atom2, record["angle"], std])
        classes.append(
            {
                "name": ligand.get("class") or "",
                "abbr": ligand.get("class_abr") or "",
                "descriptor": ligand.get("descriptor") or "",
                "description": ligand.get("description") or "",
                "procrustes": ligand.get("procrustes"),
                "count": ligand.get("count"),
                "coordination": ligand.get("coordination"),
                "distances": distances,
                "angles": angles,
            }
        )
    if missing:
        Logger().warning(
            f"Ligand atoms of {name} not found in the structure model: {', '.join(sorted(missing))}"
        )
    return {
        "metal": metal,
        "conformers": site.get("conformers") or [],
        "weight": site.get("conformer_weight", 1.0),
        "classes": classes,
    }


def build_data(st: gemmi.Structure, records: list[dict[str, Any]], title: str = "") -> dict[str, Any]:
    """Content of the HTML page: atoms of the model and metal sites. The structure is modified."""
    if not len(st):
        raise ValueError("No atoms in the structure model")
    # the same preparation as before the analysis, the numbers of the symmetry images depend on it
    st.ncs = []
    st.setup_cell_images()
    st.standardize_crystal_frame()
    scene = Scene(st)
    sites = [s for s in (convert_site(scene, record) for record in records) if s]
    if not sites:
        raise ValueError("No metal site was found in the structure model")
    return {
        "title": title or st.name or "MetalCoord",
        "elements": scene.elements,
        "residues": scene.residues,
        "atoms": scene.atoms,
        "sites": sites,
    }


def write_html(st: gemmi.Structure, records: list[dict[str, Any]], output: str, title: str = "") -> None:
    """
    Writes the 3D view of the metal sites.

    Args:
        st (gemmi.Structure): The analysed structure model. It is modified.
        records (list): Metal sites as in the MetalCoord JSON.
        output (str): The path to the output HTML file.
        title (str): Title of the page, by default the name of the structure.

    Raises:
        ValueError: If none of the metal sites is in the structure model.
    """
    data = build_data(st, records, title)
    # "<" is escaped so that no text from the input can close the script element
    text = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    before, after = TEMPLATE_PATH.read_text(encoding="utf-8").split("@@DATA@@")
    title_html = html.escape(data["title"])
    page = before.replace("@@TITLE@@", title_html) + text + after
    Path(output).write_text(page, encoding="utf-8")
