"""3UIQ has no altloc atom near its six Ca: --conformers auto must change nothing."""

import json
import subprocess
from pathlib import Path

MODEL_3UIQ = Path(__file__).parent.parent / "data" / "models" / "3uiq.cif.gz"


def _run_stats(cli_cmd, folder, mode):
    folder.mkdir()
    output = folder / "3uiq_CA.json"
    command = cli_cmd("--no-progress", "stats", "-l", "CA", "-p", str(MODEL_3UIQ))
    subprocess.run(
        [*command, "-o", str(output), "--conformers", mode],
        capture_output=True,
        text=True,
        check=True,
    )
    return output.read_bytes(), Path(f"{output}.metal_metal.json").read_bytes()


def test_3uiq_auto_equals_off(cli_cmd, tmp_path):
    off = _run_stats(cli_cmd, tmp_path / "off", "off")
    auto = _run_stats(cli_cmd, tmp_path / "auto", "auto")

    assert auto == off
    sites = json.loads(auto[0])
    assert sorted(site["sequence"] for site in sites) == list(range(905, 911))
    assert all(site["conformers"] == [] for site in sites)
    assert all(site["conformer_flags"] == [] for site in sites)
