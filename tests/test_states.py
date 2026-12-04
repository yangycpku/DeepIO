"""The state space in counts form: enumeration, index, and the map from the research code's labelled tables."""
from math import comb

import numpy as np

from deepio import states as St


def test_enumeration_and_index():
    for N in (1, 2, 3, 4):
        sp = St.state_space(N, 19)
        assert sp.S == comb(N + 19, 19) == St.n_states(N, 19)
        assert sp.s[:, 0].max() == 0 and sp.n.max() == N
        assert np.array_equal(sp.index(sp.s), np.arange(sp.S))          # the index is the row
        assert sp.R == int((sp.s[:, 1:] > 0).sum())                      # one state vector per occupied level
        assert np.all(sp.rowid[sp.row_state, sp.row_level] == np.arange(sp.R))


def test_package_order():
    """Row i holds the state whose package code (eql_ma.m encode of the descending tuple) is i."""
    sp = St.state_space(3, 19)
    D = St.tuples_from_counts(sp.s.astype(np.int64), 3)
    assert np.all(D[:, :-1] >= D[:, 1:])
    assert np.array_equal(D[:4], [[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]])
    assert np.array_equal(St.counts_from_tuples(D, 19), sp.s)


def test_from_labelled():
    """A labelled table (one entry per slot) maps to the first slot of each level."""
    sp = St.state_space(3, 19)
    D = St.tuples_from_counts(sp.s.astype(np.int64), 3)
    table = np.where(D > 0, 10.0 * D + 0.5, 0.1)                          # depends on the level only
    out, gap = St.from_labelled(D, table, 19)
    assert gap == 0.0
    i = sp.index([[0, 0, 0, 0, 2, 0, 0, 1] + [0] * 12])                 # two firms on level 4, one on 7
    assert out[i, 4] == 40.5 and out[i, 7] == 70.5 and np.isnan(out[i, 5])
