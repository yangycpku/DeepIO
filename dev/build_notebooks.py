"""Convert the py:percent sources in tutorials/ to .ipynb and execute them, so that the committed notebooks carry the
outputs of a reference run.

The sources tutorials/NN_*.py are the files to edit. This script writes tutorials/NN_*.ipynb with jupytext and runs
them top to bottom with nbclient in the tutorials/ directory, on the kernel of the Python that runs the script.
It prints the wall time of each notebook and stops at the first cell that raises.

python dev/build_notebooks.py [00 01 ...] [--quick] [--no-exec] [--timeout 1800]
  --quick    sets DEEPIO_QUICK=1 (smaller runs, as in the tests) and writes the executed notebook to dev/local/
             instead of tutorials/, so the committed outputs always come from the full run
"""
import argparse
import os
import sys
import time
from pathlib import Path

import jupytext
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
TUTORIALS = ROOT / "tutorials"


def sources(names):
    files = sorted(TUTORIALS.glob("[0-9][0-9]_*.py"))
    if names:
        files = [f for f in files if any(f.name.startswith(n) for n in names)]
    return files


def build(src, execute=True, quick=False, timeout=1800, kernel="python3"):
    """Convert one source to a notebook, execute it, and write it. Returns (path, seconds)."""
    nb = jupytext.read(src)
    nb.metadata.setdefault("kernelspec", dict(display_name="Python 3", language="python", name="python3"))
    out = (ROOT / "dev" / "local" / src.with_suffix(".ipynb").name) if quick else src.with_suffix(".ipynb")
    seconds = 0.0
    if execute:
        old = os.environ.get("DEEPIO_QUICK")
        old_strict = os.environ.get("DEEPIO_STRICT")
        os.environ["DEEPIO_STRICT"] = "1"  # statistical checks raise too, so a FAIL stops the reference build
        if quick:
            os.environ["DEEPIO_QUICK"] = "1"
        else:
            os.environ.pop("DEEPIO_QUICK", None)
        try:
            t = time.perf_counter()
            NotebookClient(nb, timeout=timeout, kernel_name=kernel, record_timing=False,
                           resources={"metadata": {"path": str(TUTORIALS)}}).execute()
            seconds = time.perf_counter() - t
        finally:
            if old is None:
                os.environ.pop("DEEPIO_QUICK", None)
            else:
                os.environ["DEEPIO_QUICK"] = old
            if old_strict is None:
                os.environ.pop("DEEPIO_STRICT", None)
            else:
                os.environ["DEEPIO_STRICT"] = old_strict
    out.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, out)
    return out, seconds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="notebook numbers, e.g. 00 01 (default: all)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-exec", action="store_true")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per cell")
    a = ap.parse_args()
    for src in sources(a.names):
        path, sec = build(src, execute=not a.no_exec, quick=a.quick, timeout=a.timeout)
        print(f"{src.name} -> {path.relative_to(ROOT)}" + (f": executed in {sec:.0f} s" if not a.no_exec else ""),
              flush=True)


if __name__ == "__main__":
    sys.exit(main())
