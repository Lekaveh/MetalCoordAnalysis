"""
Generate an interactive 3D view of the metal sites from existing JSON files from MetalCoord.
The sites from all the files are shown together in one page.

Typical usage:
ccp4-python json2html.py -i 4dl8_AF3_mc.json 4dl8_MG_mc.json 4dl8_NA_mc.json -p 4dl8.cif -o 4dl8_sites.html

The output is one self-contained HTML file which can be opened in a web browser without an internet connection.
The same page is written directly by metalCoord stats --html and metalCoord update --html.

The structure model is required as the MetalCoord JSON files do not contain coordinates. It has to be the same
model which was analysed by MetalCoord. Only the first model of the file is used.

Dependencies:
 - metalCoord (a version with the option --html)

To list all the available options, run:
ccp4-python json2html.py -h
"""

from __future__ import annotations

import argparse
import json

import gemmi

from metalCoord.logging import Logger
from metalCoord.service.site_viewer import write_html


def main(json_paths: list[str], structure_path: str, output_path: str = "metal_sites.html") -> None:
    """Generate an HTML page with a 3D view of the metal sites from the JSON files from MetalCoord."""
    records = []
    for path in json_paths:
        with open(path, encoding="utf-8") as f:
            content = json.load(f)
        if not isinstance(content, list) or not all(isinstance(s, dict) and "ligands" in s for s in content):
            raise SystemExit(f"ERROR: {path} is not a JSON file with metal sites from MetalCoord")
        records += content
    try:
        write_html(gemmi.read_structure(structure_path), records, output_path)
    except ValueError as e:
        raise SystemExit(f"ERROR: {e}")
    print(f"Output file: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "-i", help="JSON file(s) from metalCoord", type=str, required=True, nargs="+", metavar="JSON_FILE"
    )
    parser.add_argument(
        "-p", help="PDB or mmCIF file analysed by metalCoord", type=str, required=True, metavar="STRUCTURE"
    )
    parser.add_argument("-o", help="Output HTML file", type=str, default="metal_sites.html", metavar="OUTPUT")
    args = parser.parse_args()
    Logger().add_handler(True, False)
    main(args.i, args.p, args.o)
