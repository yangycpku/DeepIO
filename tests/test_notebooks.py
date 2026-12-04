"""The tutorial notebooks: each runs top to bottom in QUICK mode, and each committed .ipynb matches its source.

QUICK mode (DEEPIO_QUICK=1) shrinks the runs of a notebook (shorter simulations, fewer caps in the timings, no
z-score check) but keeps every deterministic check, which raises inside the notebook when it fails. The notebooks run from
their py:percent sources in tutorials/, converted on the fly with jupytext, on the kernel of the Python that runs
pytest. Each takes about a minute or less on an Apple M1 Max.
"""
import time
from pathlib import Path

import jupytext
import pytest
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
TUTORIALS = ROOT / "tutorials"
SOURCES = sorted(TUTORIALS.glob("[0-9][0-9]_*.py"))


@pytest.mark.parametrize("src", SOURCES, ids=lambda p: p.stem)
def test_notebook_runs_quick(src, monkeypatch):
    monkeypatch.setenv("DEEPIO_QUICK", "1")
    nb = jupytext.read(src)
    t = time.perf_counter()
    NotebookClient(nb, timeout=600, kernel_name="python3", record_timing=False,
                   resources={"metadata": {"path": str(TUTORIALS)}}).execute()
    print(f"{src.name}: {time.perf_counter() - t:.0f} s in QUICK mode")


@pytest.mark.parametrize("src", SOURCES, ids=lambda p: p.stem)
def test_ipynb_matches_source(src):
    """The committed notebook has the cells of its source (dev/build_notebooks.py writes it)."""
    ipynb = src.with_suffix(".ipynb")
    assert ipynb.exists(), f"{ipynb.name} is missing: run python dev/build_notebooks.py"
    a, b = jupytext.read(src), jupytext.read(ipynb)
    cells = lambda nb: [(c.cell_type, c.source.strip()) for c in nb.cells]
    assert cells(a) == cells(b), f"{ipynb.name} differs from {src.name}: run python dev/build_notebooks.py"
    assert all(c.get("outputs") is not None for c in b.cells if c.cell_type == "code")
