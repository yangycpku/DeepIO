"""The tutorial notebooks: each runs top to bottom in QUICK mode, and each committed .ipynb matches its source.

QUICK mode (DEEPIO_QUICK=1) shrinks the runs of a notebook (shorter simulations, fewer caps in the timings, no z-score
check; NNs of 32 units trained for 3 iterations) but keeps every deterministic check, which raises inside the notebook
when it fails, while statistical checks only print. The notebooks run from their py:percent sources in tutorials/,
converted on the fly with jupytext, on the kernel of the Python that runs pytest. Each takes about a minute and a half
or less on an Apple M1 Max. Notebook 02 gets one extra cell: its loop written out must give the parameters of dl.solve,
the loop that notebooks 03 and 04 import.
"""
import time
from pathlib import Path

import jupytext
import nbformat
import pytest
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
TUTORIALS = ROOT / "tutorials"
SOURCES = sorted(TUTORIALS.glob("[0-9][0-9]_*.py"))

EXTRA = {"02_nn_every_state": """
_ref = dl.solve(cfg)
_gap = max(float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) / max(float(np.max(np.abs(np.asarray(b)))), 1e-30)
           for a, b in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(_ref.params)))
assert len(_ref.history) == it, (len(_ref.history), it)
assert _gap <= 1e-6, f"the loop of notebook 02 and dl.solve differ: relative gap {_gap:.2e}"
print(f"notebook loop and dl.solve: {it} iterations each, largest relative gap of the parameters {_gap:.1e}")
"""}


@pytest.mark.parametrize("src", SOURCES, ids=lambda p: p.stem)
def test_notebook_runs_quick(src, monkeypatch):
    monkeypatch.setenv("DEEPIO_QUICK", "1")
    nb = jupytext.read(src)
    if src.stem in EXTRA:
        nb.cells.append(nbformat.v4.new_code_cell(EXTRA[src.stem].strip()))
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
