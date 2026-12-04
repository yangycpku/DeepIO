"""State vectors of the quality ladder model in counts form.

Industry state. As in Section 2.1 of the paper, an industry state s = (s_1, ..., s_K) counts the incumbents on each
quality level, with n(s) = sum_omega s_omega <= Nbar firms. In code a state is an integer array of length K + 1 whose
column omega holds s_omega; column 0 is always 0, so that a quality level indexes its column directly.

State vector. We write a firm's state vector as (omega_i, s), its own level and the industry state that includes the
firm, because the paper's equations (bellman)-(lambda) are written that way: V(omega_i, s), x(omega_i, s),
chi(omega_i, s). The rivals' counts s_{-i} = s - e_{omega_i} are formed where an equation needs them (equation (W)).
Tables of values and policies are dense arrays of shape (S, K + 1): entry [i, omega] belongs to a firm on level
omega at the state with index i, and is NaN where no firm is on that level. Column 0 of a value table holds the
scrap value phi, the value of a firm that has fallen to level 0, so V[index(s'), omega'] is the paper's
V(omega', s') for every successor, including omega' = 0.

Order and index. States are ordered as in the Matlab package of Pakes, Gowrisankaran and McGuire (eql_ma.m `encode`),
so that our state index equals the package's state code and the research tables map row by row. The package stores
a state as a weakly descending Nbar-tuple of levels, d_0 >= d_1 >= ... >= d_{Nbar-1} >= 0 (0 = empty slot), and its
code is the rank of that tuple in the combinatorial number system,
    code(d) = sum_i C(d_i + Nbar - 1 - i, d_i - 1)     (terms with d_i = 0 are zero).
`rank` computes it from the counts: d_i is the level of the (i + 1)-th best firm. There are C(Nbar + K, K) states.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations_with_replacement
from math import comb

import numpy as np


def n_states(Nbar, K):
    """Number of industry states with at most Nbar firms on K levels, C(Nbar + K, K)."""
    return comb(Nbar + K, K)


def code_table(Nbar, K):
    """T[d, i] = C(d + Nbar - 1 - i, d - 1) for level d = 0..K+1 (zero for d = 0) and slot i = 0..Nbar-1, so that the
    index of a descending tuple d is sum_i T[d_i, i]. Level K + 1 is included so that a lookup never overflows."""
    T = np.zeros((K + 2, Nbar), dtype=np.int64)
    for d in range(1, K + 2):
        for i in range(Nbar):
            T[d, i] = comb(d + Nbar - 1 - i, d - 1)
    return T


def tuples_from_counts(s, Nbar, xp=np):
    """Descending Nbar-tuples (zero padded) of counts s (..., K + 1): d_i = number of levels l >= 1 on or above which
    more than i firms sit, which is the level of the (i + 1)-th best firm."""
    above = xp.cumsum(s[..., ::-1], axis=-1)[..., ::-1][..., 1:]       # (..., K): firms on levels >= l, l = 1..K
    return (above[..., None, :] > xp.arange(Nbar)[:, None]).sum(-1)


def counts_from_tuples(D, K):
    """Counts (..., K + 1) of descending tuples D (..., Nbar); empty slots (level 0) are not counted."""
    D = np.asarray(D, dtype=np.int64)
    s = np.zeros(D.shape[:-1] + (K + 1,), dtype=np.int64)
    for j in range(D.shape[-1]):
        np.add.at(s, (*np.indices(D.shape[:-1]), D[..., j]), 1)
    s[..., 0] = 0
    return s


def rank(s, T, xp=np):
    """Index of the industry states s (..., K + 1) in the table with code table T (works with numpy or jax.numpy)."""
    Nbar = T.shape[1]
    d = tuples_from_counts(s, Nbar, xp)
    return T[d, xp.arange(Nbar)].sum(-1)


@dataclass(frozen=True, eq=False)
class StateSpace:
    """All industry states with at most Nbar firms on K levels, and all state vectors (omega, s).

    s          (S, K + 1) counts per level, in the package's order (row i has index i)
    n          (S,) number of firms n(s)
    T          (K + 2, Nbar) code table used by `index`
    row_state  (R,) state index of every state vector (omega, s) with s_omega >= 1, sorted by state, then level
    row_level  (R,) its quality level omega
    rowid      (S, K + 1) the row of (omega, s), -1 where s_omega = 0
    """
    Nbar: int
    K: int
    s: np.ndarray
    n: np.ndarray
    T: np.ndarray
    row_state: np.ndarray
    row_level: np.ndarray
    rowid: np.ndarray

    @property
    def S(self):
        return len(self.s)

    @property
    def R(self):
        return len(self.row_state)

    @property
    def occupied(self):
        """(S, K + 1) boolean: a firm sits on level omega (column 0 is False)."""
        return self.s > 0

    def index(self, s):
        """Index of industry states s (..., K + 1) (numpy)."""
        return rank(np.asarray(s), self.T)

    def empty_table(self, fill=np.nan, dtype=np.float64):
        return np.full((self.S, self.K + 1), fill, dtype=dtype)


@lru_cache(maxsize=16)
def state_space(Nbar, K):
    """Enumerate every industry state with at most Nbar firms on levels 1..K (cached)."""
    D = np.array(list(combinations_with_replacement(range(K + 1), Nbar)), dtype=np.int64)[:, ::-1]
    T = code_table(Nbar, K)
    order = np.argsort(T[D, np.arange(Nbar)].sum(1))
    D = D[order]
    s = counts_from_tuples(D, K).astype(np.int8)
    assert np.array_equal(rank(s, T), np.arange(len(s))), "the enumeration must follow the package's code order"
    row_state, lev = np.nonzero(s[:, 1:] > 0)
    row_level = lev + 1
    rowid = np.full((len(s), K + 1), -1, dtype=np.int64)
    rowid[row_state, row_level] = np.arange(len(row_state))
    for a in (s, row_state, row_level, rowid):
        a.setflags(write=False)
    return StateSpace(Nbar=Nbar, K=K, s=s, n=s.sum(1).astype(np.int64), T=T, row_state=row_state,
                      row_level=row_level, rowid=rowid)


def from_labelled(dtable, table, K, check_ties=True):
    """Map a table of the research code (labelled form) to the counts form.

    dtable (S, Nbar) holds every state as a weakly descending tuple of levels in the package's order, and table
    (S, Nbar) holds one entry per slot (a value, an investment or an exit flag). The counts form keeps one entry per
    level: that of the first slot on the level (firms on one level are symmetric, and at a fixed point the research
    tables agree across tied slots to the solver's tolerance). Returns (out (S, K + 1), max_tie_gap), where
    max_tie_gap is the largest difference between tied slots (0 for flags that agree)."""
    dtable = np.asarray(dtable, dtype=np.int64)
    S, Nbar = dtable.shape
    sp = state_space(Nbar, K)
    assert S == sp.S and np.array_equal(counts_from_tuples(dtable, K), sp.s), "dtable is not in the package's order"
    table = np.asarray(table)
    is_bool = table.dtype == bool
    out = np.full((S, K + 1), False if is_bool else np.nan, dtype=table.dtype if is_bool else np.float64)
    first = np.ones((S, Nbar), dtype=bool)
    first[:, 1:] = dtable[:, 1:] != dtable[:, :-1]
    occ = dtable > 0
    i, j = np.nonzero(first & occ)
    out[i, dtable[i, j]] = table[i, j]
    gap = 0.0
    if check_ties:
        ii, jj = np.nonzero(occ)
        ref = out[ii, dtable[ii, jj]]
        diff = table[ii, jj] != ref if is_bool else np.abs(table[ii, jj] - ref)
        gap = float(diff.max()) if diff.size else 0.0
    return out, gap
