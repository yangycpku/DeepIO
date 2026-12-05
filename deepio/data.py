"""The shipped data: exact MPE tables at M = 5 and exact moments (see DATA.md for the source of every file).

Solution files data/pm_M5_N<Nbar>.npz hold, in the counts form of `states.py`:
    states  (S, K + 1) int8     the industry state of each row (row i has index i)
    value   (S, K + 1) float64  V(omega, s); column 0 = phi; NaN where s_omega = 0
    x       (S, K + 1) float64  investment x(omega, s)
    exit    (S, K + 1) bool     exit decision chi(omega, s)
    entry   (S,)       bool     entry decision lambda(s) at s read as a post-exit state
    meta    JSON string         primitives, cap, tolerance and source
data/moments.json holds simulated moments of the exact MPE and the published tables of PM94 and PM01.
data/paper_runtimes.json holds the times to convergence behind the paper's runtime figure and its table of the
conventional method (`paper_runtimes`; written by dev/make_paper_runtimes.py).
"""
import hashlib
import json
import os
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .conventional import Solution
from .params import Params
from .states import state_space

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DEEPIO_DATA", ROOT / "data"))
DATA_MD = ROOT / "DATA.md"


def solution_path(Nbar, M=5):
    return DATA_DIR / f"pm_M{M:g}_N{Nbar}.npz"


def save_solution(path, sol, **meta):
    """Write a Solution in the shipped format (compressed npz); meta adds fields to the JSON header."""
    head = dict(Nbar=sol.Nbar, params=asdict(sol.par), **meta)
    np.savez_compressed(path, states=state_space(sol.Nbar, sol.par.K).s, value=sol.V, x=sol.x,
                        exit=sol.exit, entry=sol.entry, meta=json.dumps(head))


def load_solution(Nbar=None, M=5, path=None):
    """Load a shipped exact MPE as a Solution (by cap and market size, or by path)."""
    path = Path(path) if path is not None else solution_path(Nbar, M)
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
        par = Params(**meta["params"])
        sol = Solution(Nbar=int(meta["Nbar"]), par=par, V=z["value"], x=z["x"], exit=z["exit"].astype(bool),
                       entry=z["entry"].astype(bool), info=meta)
        assert np.array_equal(z["states"], sol.space.s), "the file's states are not in the package's order"
    return sol


def paper_runtimes():
    """The paper's times to convergence (data/paper_runtimes.json): the conventional method and the deep learning
    method by market size, with their sources."""
    with open(DATA_DIR / "paper_runtimes.json") as f:
        return json.load(f)


def load_moments():
    """Exact moments and published tables (data/moments.json)."""
    with open(DATA_DIR / "moments.json") as f:
        return json.load(f)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def recorded_hashes(data_md=DATA_MD):
    """{file name: sha256} from the table of DATA.md (rows that name a data/ file and a 64-digit hash)."""
    out = {}
    for line in Path(data_md).read_text().splitlines():
        m = re.search(r"`data/([^`]+)`.*?\b([0-9a-f]{64})\b", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def verify_hashes(data_md=DATA_MD):
    """{file name: (recorded hash, actual hash, equal)} for every file listed in DATA.md."""
    return {f: (h, sha256(DATA_DIR / f), sha256(DATA_DIR / f) == h) for f, h in recorded_hashes(data_md).items()}
