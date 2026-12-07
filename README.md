# MetalCoord
# Metal Coordination Analysis Tool

[Improving macromolecular structure refinement with metal-coordination restraints](https://doi.org/10.1107/S2059798324011458)

Kaveh H. Babai, Fei Long, Martin Malý, Keitaro Yamashitad and Garib N. Murshudov (2024)

Acta Crystallogr. D80, Part 12

## Overview

The Metal Coordination Analysis Tool is a Python application designed for analyzing metal coordination in biological macromolecules such as proteins and nucleic acids. This tool provides a set of functionalities to process molecular structures, identify metal coordination sites, and generate insightful visualizations.

## Features

- **Metal Coordination Analysis**: The application can automatically detect metal coordination sites within given molecular structures and provide distance and angle statistics for these metal structures.

- **Ligand Update**: Based coordination analysis update distances and angles of specified metal containing ligands.

- **Coordination List**: Provides a list of coordination numbers for the given parameters.

- **Pdb list**: Provide  list of pdb with their resolution for the specific ligand

- **3D View of Metal Sites**: Write the analysed metal sites as one interactive HTML file with atom names, distances and angles (`--html`).

- **Ideal Class Table**: Export ideal classes with class code and atom coordinates as JSON/HTML.

## Installation

### Prerequisites

- Python>=3.9
- gemmi>=0.6.2
- numpy>=1.26
- pandas>=2.0.0
- tqdm>=4.0.0
- scipy>=1.0.0
- scikit-learn>=1.4.0

### Installation

pip install git+https://github.com/Lekaveh/MetalCoordAnalysis


### Usage
- **Metal Coordination Analysis**: 
    - metalCoord [--no-progress] stats -p <PDB_CODE|PDB_FILE> -o OUTPUT_JSON_FILE [-l <LIGAND_CODE> ] [-d <DISTANCE_THRESHOLD>] [-t <PROCRUSTES_DISTANCE_THRESHOLD>] [-m <MINIMUM_SAMPLE_SIZE>] [--ideal_angles] [-s] [--conformers <off|auto>] [--save] [--html] [--use-pdb] [-c <MAXIMUM_COORDINATION_NUMBER>] [--cl <PREDEFINED_CLASS>] [--debug] [--debug-level <summary|detailed|max>] [--debug-output <DEBUG_OUTPUT>]
        - -l, --ligand: Ligand code. If not specified, all metal-containing ligands will be analyzed.
        - -o, --output: Output JSON file.
        - -p, --pdb: PDB code or PDB file.
        - -d, --dist: Distance threshold (default: 0.5, range: 0-1).<br> *A threshold to* $d$ *to select atom is* $(r_1 + r_2)*(1 + d)$
        - -t, --threshold: Procrustes distance threshold (default: 0.3, range: 0-1).
        - -m, --min_size: Minimum sample size for statistics (default: 30).
        - -x, --max_size: Maximum sample size for statistics (default: 2000).
        - --ideal-angles: Provide only ideal angles.
        - -s, --simple: Simple distance-based filtering.
        - --conformers: `off` (default) writes one site per metal, built for one altloc conformer: the one with the highest occupancy in its residue or, with a predefined class (`--cl`), the best one that takes the class. A warning names the conformers left out; the donors of these conformers get no restraints. `auto` writes one site per conformer. A site whose altloc letters contradict each other is not split and gets the flag `inconsistent-letters` in the JSON.
        - --save: Save COD files used in statistics.
        - --html: Write an interactive 3D view of the metal sites to `<OUTPUT_JSON_FILE>.html`. Without `-l`, one page with the sites of all ligands is written to the output directory. See [3D view of metal sites](#3d-view-of-metal-sites).
        - --use-pdb Use COD structures based on pdb coordinates.
        - -c, --coordination: Defines maximum coordination number.
        - --cl Predefined class or  "most_common" for the most frequent coordination class
        - --metal_distance: Metal-metal distance threshold (default: 0.3, range: 0-1).
        - --debug: Write debug sidecar files (`.debug.json` and `.debug.md`).
        - --debug-level: Debug detail level (`summary`, `detailed`, or `max`; default: `detailed`).
        - --debug-output: Optional debug output override. For a single output, use file or directory. For multi-ligand stats, this must be a directory.
        - --no-progress: Do not show progress bars
- **Ligand Update**: 
    - metalCoord [--no-progress] update -i <INPUT_CIF_FILE> -o <OUTPUT_CIF_FILE> [-p <PDB_CODE|PDB_FILE>] [-d <DISTANCE_THRESHOLD>] [-t <PROCRUSTES_DISTANCE_THRESHOLD>] [-m <MINIMUM_SAMPLE_SIZE>] [--ideal_angles] [-s] [--conformers <off|auto>] [--save] [--html] [--use-pdb] [-c <MAXIMUM_COORDINATION_NUMBER>] [--cif] [--cl <PREDEFINED_CLASS>] [--debug] [--debug-level <summary|detailed|max>] [--debug-output <DEBUG_OUTPUT>]
        - -i, --input: CIF file.
        - -o, --output: Output CIF file.
        - -p, --pdb: PDB code or PDB file.
        - -d, --dist: Distance threshold (default: 0.5, range: 0-1).<br> *A threshold to* $d$ *to select atom is* $(r_1 + r_2)*(1 + d)$
        - -t, --threshold: Procrustes distance threshold (default: 0.3, range: 0-1).
        - -m, --min_size: Minimum sample size for statistics (default: 30).
        - -x, --max_size: Maximum sample size for statistics (default: 2000).
        - --ideal-angles: Provide only ideal angles.
        - -s, --simple: Simple distance-based filtering.
        - --conformers: altloc conformers of the metal sites, `off` (default) or `auto`. The update uses one conformer in both modes, chosen as by `off` in the `stats` mode. A site whose altloc letters contradict each other is not split and gets the flag `inconsistent-letters` in the JSON.
        - --html: Write an interactive 3D view of the metal sites to `<OUTPUT_CIF_FILE>.html`. With `--cif`, it shows the monomer with the coordinates from the input CIF file. See [3D view of metal sites](#3d-view-of-metal-sites).
        - --use-pdb Use COD structures based on pdb coordinates.
        - -c, --coordination: Defines maximum coordination number.
        - --cif: Read coordinates from mmCIF file
        - --cl Predefined class or  "most_common" for the most frequent coordination class
        - --debug: Write debug sidecar files (`.debug.json` and `.debug.md`).
        - --debug-level: Debug detail level (`summary`, `detailed`, or `max`; default: `detailed`).
        - --debug-output: Optional debug output override (file or directory).
        - --no-progress: Do not show progress bars
- **Coordination List**: 
    - metalCoord [--no-progress] coord [-n <COORDINATION_NUMBER>] [-m <METAL_ELEMENT_NAME>] [-o <OUTPUT_JSON_FILE>] [--cod]
        - -n, --number: Coordination number.
        - -m, --metal: Metal element name.
        - -o, --output: Output JSON file
        - --cod: Include IDs of the COD structures
        - --no-progress: Do not show progress bars
- **List of PDBs**: 
    - metalCoord [--no-progress] pdb -l <LIGAND_CODE> [-o <OUTPUT_JSON_FILE>]
        - -l, --ligand: Ligand code.
        - -o, --output: Output JSON file
        - --no-progress: Do not show progress bars
- **Ideal Class Table**:
    - metalCoord [--no-progress] table [-o <OUTPUT_FOLDER>] [--format <json|html|both>]
        - -o, --output-folder: Output folder (default: current directory).
        - --format: Output format (`json`, `html`, or `both`; default: `json`).
        - Output files:
            - `<OUTPUT_FOLDER>/metalcoord_table.json`
            - `<OUTPUT_FOLDER>/metalcoord_table.html` (for `html`/`both`)
        - --no-progress: Do not show progress bars
- **Batch Config Mode**:
    - metalCoord [--no-progress] batch --config <BATCH_JSON_FILE> [--dry-run]
        - -f, --config: JSON config for batch execution.
        - --dry-run: Validate config and planned outputs without running analysis jobs.
        - Exit codes:
            - `0`: all jobs succeeded, or valid dry-run
            - `1`: one or more jobs failed (execution continues)
            - `2`: invalid JSON/config schema

### 3D view of metal sites

With `--html`, `stats` and `update` write one self-contained HTML file. It contains the atoms of the model, the MetalCoord results and the viewer, so it opens in a web browser (with WebGL 2) without an internet connection and can be sent to others as a single file.

```
metalCoord stats -l CU -p 3kw8.cif -o 3kw8_CU.json --html     # 3kw8_CU.json.html
metalCoord stats -p 4dl8.cif -o 4dl8_stats --html             # 4dl8_stats/4dl8.html, all ligands
metalCoord update -i SF4.cif -o SF4_new.cif -p 5d8v --html    # SF4_new.cif.html
```

- The list on the left opens all metal sites together or one site with its coordination polyhedron.
- Pointing at an atom shows its name, occupancy, B factor and distance from the metal. A click keeps the name in the view.
- **Distance**, **Angle** and **Torsion** measure between 2, 3 or 4 clicked atoms. The vertex of an angle is the second atom. The results are listed on the right and can be copied.
- The tables compare the distances and angles in the model with the MetalCoord targets. Δ/σ is the deviation in standard deviations, highlighted above 2 and 3. A click on a row shows the value in the 3D view. If a distance has more targets, the closest one is used.
- If MetalCoord reports more classes for a site, buttons above the table switch between them.
- Mouse: drag to rotate, right-drag (or Shift/Ctrl + drag) to move, wheel to zoom, double-click to centre on an atom. Keys: `N`, `D`, `A`, `T` choose name, distance, angle or torsion, `R` resets the view, `B` changes the background, `Esc` cancels a measurement.

Atoms marked `*` belong to symmetry copies; only symmetry copies of residues that coordinate the metal are shown. Electron density is not shown. If the page cannot be written, MetalCoord logs a warning and the other outputs are not affected.

To show existing JSON files, or several of them in one page, use [tutorial/json2html.py](tutorial/json2html.py):

```
python json2html.py -i 4dl8_AF3_mc.json 4dl8_MG_mc.json 4dl8_NA_mc.json -p 4dl8.cif -o 4dl8_sites.html
```

### Debug mode

When `--debug` is enabled for `stats` or `update`, MetalCoord writes two sidecar files next to the main output by default:

- `<output>.debug.json`
- `<output>.debug.md`

The debug JSON contains:

- `domain_report`: chemistry-first stepwise narrative of the analysis process.
- `descriptor_info`: linear descriptor generation details (class code, ordering, index mapping, and descriptor string).
- `trace`: structured analysis trace for sites, candidates, and selected strategy.
- `logs`: captured runtime logs.

Debug level controls detail:

- `summary`: chosen descriptor/class per metal site.
- `detailed`: chosen + top candidate geometries (up to top 3 plus chosen if different).
- `max`: all candidates plus raw arrays where available.

`--debug-output` behavior:

- single-output `stats` or `update`: may be a file path or directory path.
- multi-ligand `stats` (no `-l`): must be a directory.

### Grouped fallback for triangle-like coordination

MetalCoord can automatically handle triangle-like cases such as metal-atom-atom-metal motifs. Coordinated non-metal atoms that are connected through a non-metal bond path of up to three edges are collapsed to a centroid (`Q1`, `Q2`, …), and the ideal class is fitted against this lower-coordination centroid view.

The centroid view is classified for every site, whether or not direct ideal-class matching succeeded. The farthest-contact cleanup runs only when both the direct and the centroid view find no class; the cleaned site is then classified both directly and as a centroid view. A forced class (`--cl`) that fits none of the observed views raises an error only when the cleaned site does not fit it either.

The best class still prefers the highest coordination number, so when a direct class exists, centroid-view classes are extra entries in the JSON and do not change the CIF output. For grouped fallback entries, `coordination` is the collapsed class coordination, `count` is `-1`, and `description` is `Grouped fallback (<n> groups collapsed)`. A collapsed group is reported only through its centroid: a metal→centroid distance in `grouped_base` and centroid angles in `grouped_angles`, with the centroid object listing its member atoms. `base`, `pdb` and `angles` hold only atoms that were not collapsed. `order` and the descriptor show each group as `Q`. Centroid restraints are written to the JSON only, not to the CIF.

### Batch mode

Batch mode runs multiple `stats` and `update` jobs from one JSON file.
Relative paths in the JSON are resolved relative to the JSON file location.

Batch outputs:

- `<output_root>/batch_report.json`
- `<output_root>/batch_report.md`

Minimal structure:

```json
{
  "version": 1,
  "output_root": "./outputs",
  "stats_output_dir": "./outputs/stats",
  "update_output_dir": "./outputs/update",
  "defaults": {
    "dist": 0.5,
    "threshold": 0.3,
    "min_size": 30,
    "max_size": 2000,
    "coordination": 1000,
    "ideal_angles": false,
    "simple": false,
    "conformers": "off",
    "save": false,
    "html": false,
    "use_pdb": false,
    "cl": null,
    "debug": false,
    "debug_level": "detailed",
    "debug_output": null
  },
  "stats": {
    "defaults": {
      "metal_distance": 0.3
    },
    "jobs": [
      {
        "name": "cu_3kw8",
        "ligand": "CU",
        "pdb": "./inputs/3kw8.cif",
        "output": "./outputs/stats/custom_cu_3kw8.json",
        "debug": true
      },
      {
        "name": "all_4dl8",
        "pdb": "./inputs/4dl8.cif"
      }
    ]
  },
  "update": {
    "defaults": {
      "cif": false
    },
    "jobs": [
      {
        "name": "sf4_from_pdb",
        "input": "./dicts/SF4.cif",
        "pdb": "5d8v"
      },
      {
        "name": "nom_from_cif",
        "input": "./dicts/NOM.cif",
        "cif": true
      }
    ]
  }
}
```

Output naming defaults when `output` is omitted:

- `stats` with `ligand`: `<stats_output_dir>/<pdb_stem>_<ligand>.json`
- `stats` without `ligand`: `<stats_output_dir>/<pdb_stem>` (directory)
- `update`: `<update_output_dir>/<input_stem>.cif`

Merge precedence:

- global `defaults` -> mode `defaults` -> job fields

### Tutorial
For a step-by-step tutorial on how to use the Metal Coordination Analysis Tool, visit the [tutorial page](https://github.com/Lekaveh/MetalCoordAnalysis/blob/master/tutorial/tutorial.rst).

This ensures users have clear guidance and an easy way to access additional information through the tutorial.
