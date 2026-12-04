"""The price game against the research code's profits (shipped in data/profits_reference.npz)."""
import numpy as np

from deepio import data, static_game as G, states as St

TOL = 1e-10


def test_profits_all_states_nbar3(par):
    with np.load(data.DATA_DIR / "profits_reference.npz") as z:
        ref = z["N3_profit"]
    pi = G.profit_table(3, par)
    occ = St.state_space(3, par.K).occupied
    assert np.all(np.isnan(pi[~occ])) and not np.any(np.isnan(pi[occ]))
    assert np.max(np.abs(pi - ref)[occ]) < TOL


def test_profits_sample_nbar6(par):
    with np.load(data.DATA_DIR / "profits_reference.npz") as z:
        i, lev, ref = z["N6_state"], z["N6_level"], z["N6_profit"]
    sp = St.state_space(6, par.K)
    m, sigma = G.nash_markups(sp.s[i], 6, par)
    pi = par.M * sigma[np.arange(len(i)), lev] * m[np.arange(len(i)), lev]
    assert np.max(np.abs(pi - ref)) < TOL


def test_foc_and_phantoms(par):
    """Prices solve p - mc = 1 / (1 - sigma); a phantom product (level 0) lowers the other firms' profits."""
    s = np.zeros((1, par.K + 1), dtype=np.int64)
    s[0, 5] = 2
    m, sigma = G.nash_markups(s, 2, par)
    assert abs(m[0, 5] * (1 - sigma[0, 5]) - 1) < 1e-12
    m3, sigma3 = G.nash_markups(s, 3, par)                              # one empty slot priced as a product
    assert sigma3[0, 0] > 0 and sigma3[0, 5] < sigma[0, 5]
