"""The shipped files: hashes recorded in DATA.md and the layout of the solution files."""
import numpy as np
import pytest

from deepio import data


def test_hashes_match_data_md():
    rec = data.verify_hashes()
    assert {"pm_M5_N4.npz", "pm_M5_N5.npz", "pm_M5_N6.npz", "moments.json", "profits_reference.npz"} <= set(rec)
    bad = {f: v[:2] for f, v in rec.items() if not v[2]}
    assert not bad, f"hash mismatch: {bad}"


@pytest.mark.parametrize("N", [4, 5, 6])
def test_solution_layout(N):
    sol = data.load_solution(N)
    occ = sol.space.occupied
    assert sol.V.shape == (sol.space.S, sol.par.K + 1) and sol.entry.shape == (sol.space.S,)
    assert np.all(sol.V[:, 0] == sol.par.phi)
    assert not np.isnan(sol.V[occ]).any() and np.isnan(sol.V[:, 1:][~occ[:, 1:]]).all()
    assert np.all(sol.V[sol.exit] == sol.par.phi) and np.all(sol.x[sol.exit] == 0.0)
    assert np.all(sol.V[occ & ~sol.exit] > sol.par.phi)
    assert not sol.entry[sol.space.n == N].any()                       # no entry when the cap binds
