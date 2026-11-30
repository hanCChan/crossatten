"""Export the editable schematics with Inkscape's vector PDF backend."""

import argparse
from pathlib import Path
import shutil
import subprocess

from build_tables import HERE
from draw_schematics import STEMS, generate
from figure_policy import can_generate


def find_inkscape():
    for name in ("inkscape.com", "inkscape"):
        found = shutil.which(name)
        if found:
            return found
    installed = Path("C:/Program Files/Inkscape/bin/inkscape.com")
    if installed.is_file():
        return str(installed)
    raise SystemExit("Inkscape is required to export the three schematic PDFs")


def export(inkscape, folder):
    for stem in STEMS:
        if folder == HERE / 'figures' and not can_generate(stem):
            continue
        subprocess.run([inkscape, str(folder / f"{stem}.svg"), "--export-type=pdf",
                        f"--export-filename={folder / (stem + '.pdf')}"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alternatives", action="store_true")
    args = parser.parse_args()
    inkscape = find_inkscape()
    subprocess.run([inkscape, "--version"], check=True)
    generate(HERE / "figures")
    export(inkscape, HERE / "figures")
    if args.alternatives:
        folder = HERE / "output/figure_review/alternatives"
        generate(folder, alternative=True)
        export(inkscape, folder)
