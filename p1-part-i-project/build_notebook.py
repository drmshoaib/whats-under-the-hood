"""Build and execute the Part I project notebook from p1_source.py.

p1_source.py is the single source of truth: plain Python with "# %%" (code) and "# %% [markdown]" (markdown) cell
markers. This script converts it to p1_part_i_project.ipynb, executes it top to bottom in a fresh kernel, and saves
the notebook with its outputs, so the published file shows exactly what a clean run produces.

    python build_notebook.py            # build and execute (several minutes; downloads the data on first run)
    python build_notebook.py --no-run   # build without executing

Requires nbformat, nbclient and ipykernel.
"""
import argparse, re, sys, time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
SRC, OUT = HERE / "p1_source.py", HERE / "p1_part_i_project.ipynb"


def to_cells(source: str):
    """Split source at cell markers; markdown cells have their leading '# ' stripped."""
    cells = []
    for block in re.split(r"^# %%", source, flags=re.M)[1:]:
        header, _, body = block.partition("\n")
        body = body.strip("\n")
        if header.strip() == "[markdown]":
            text = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in body.splitlines())
            cells.append(nbformat.v4.new_markdown_cell(text))
        elif body.strip():
            cells.append(nbformat.v4.new_code_cell(body))
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-run", action="store_true", help="write the notebook without executing it")
    args = ap.parse_args()
    nb = nbformat.v4.new_notebook(cells=to_cells(SRC.read_text(encoding="utf-8")))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    if not args.no_run:
        t = time.perf_counter()
        NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
        print(f"executed in {time.perf_counter() - t:.0f} s", file=sys.stderr)
    nbformat.validate(nb)
    nbformat.write(nb, OUT)
    print(f"wrote {OUT.name}: {len(nb.cells)} cells", file=sys.stderr)


if __name__ == "__main__":
    main()
