"""Execute the four project notebooks headlessly and fail on the first cell error.

Each notebook locates the repository root itself, so the result must not depend on where Jupyter
was started. This script checks exactly that: it runs every notebook from a chosen working
directory (the repository root by default, or ``notebooks/`` with ``--cwd notebooks``).

    uv run python scripts/run_notebooks.py                 # from the repository root
    uv run python scripts/run_notebooks.py --cwd notebooks # as if opened inside notebooks/
    uv run python scripts/run_notebooks.py --save          # also store outputs in the .ipynb files

The kernel is the Python interpreter running this script (``python3`` kernel of the active
environment), so no registered kernelspec is required.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("[0-9][0-9]_*.ipynb"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cwd", default=".", help="working directory relative to the repository root")
    parser.add_argument("--save", action="store_true", help="write executed outputs back to the notebooks")
    parser.add_argument("--timeout", type=int, default=600, help="per-cell timeout in seconds")
    args = parser.parse_args()

    workdir = (ROOT / args.cwd).resolve()
    for path in NOTEBOOKS:
        notebook = nbformat.read(path, as_version=4)
        kernelspec = notebook.metadata.get("kernelspec")
        client = NotebookClient(
            notebook,
            timeout=args.timeout,
            kernel_name="python3",
            resources={"metadata": {"path": str(workdir)}},
        )
        client.execute()
        print(f"ok  {path.relative_to(ROOT)}  (cwd={workdir.relative_to(ROOT) or '.'})")
        if args.save:
            if kernelspec is not None:
                notebook.metadata["kernelspec"] = kernelspec
            nbformat.write(notebook, path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
