"""The conventional method (Pakes and McGuire 1994): value function iteration on a table of every state vector.

This module implements Algorithm 1 of the paper in the counts form of `states.py`, with the rules of the
Pakes-Gowrisankaran-McGuire package as the research code runs it (Appendix B.2 of the paper):

  * Exit. Each firm compares the value of staying with the scrap value phi, equation (chi). The package breaks
    ties by a fixed order: a firm exits if staying is worth at most phi or if a firm on a higher level exits
    (the "cascade"). So in an iteration, every firm on or below the highest level where staying is worth <= phi exits.
  * Entry. The potential entrant decides at the post-exit state of the current exit policy, equations (Ve) and
    (lambda): it pays phi^e, does not invest in its first period, and appears on omega^e - zeta next period; the
    incumbents keep their levels, invest x(l, s^x) at the post-exit state s^x and do not exit. It enters if
    V^e >= phi^e and fewer than Nbar firms remain. As in the package, when the own firm's current policy is to exit,
    the post-exit state that decides entry excludes it (an entrant still needs a free slot next to the own firm).
  * Expectations, equation (W). Given its own outcome nu, the firm's continuation value W(nu | omega, s) sums over
    the rivals' success counts u_l on each level (a product of binomials), the common shock zeta and the entry
    outcome. A firm on level K that succeeds stays on K; a firm that falls to level 0 gets phi.
  * Investment, equation (x), in the package's form: r = 1 / (beta a DeltaW) if DeltaW > 0 and 1 otherwise, clipped
    to [R_FLOOR, 1]; the success probability is rho = 1 - sqrt(r) and x = rho / (a (1 - rho)).
  * Updates. Every state is updated from the tables of the previous iteration (Gauss-Jacobi across states). The package
    also updates the firms within a state from the top level down, so that a lower firm sees the new investment of
    the firms above it; we update all firms of a state at once (Jacobi), which reaches the same fixed point in about
    the same number of iterations in the research runs.
  * The cap loop. The method solves Nbar = 1, 2, ... in turn, each started from the solution with one firm fewer,
    and stops at each cap when no value changes by more than a tolerance (sup norm).

Two implementations compute the same iteration:
  NumPy  `iteration_numpy`: vectorized over state vectors with a precomputed index of every successor state
         (tables only).
  JAX    `bellman(value_fn, own, s, ...)`: the right side of equation (bellman) at a batch of state vectors for ANY
         next-period value function value_fn(omega', s') -- a table lookup here, an NN in the deep learning method.
         `JaxIteration` applies it to the whole table (method="generic"), or uses the precomputed successor index
         (method="fast", a table-only path tested equal to the generic one).
The conventional method needs float64 (values reach about 190, where the spacing of float32 numbers exceeds the
tolerance 1e-5), so this module turns on float64 in JAX; NN code asks for float32 explicitly.
"""
import time
from dataclasses import dataclass, field
from functools import lru_cache
from math import comb

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp            # noqa: E402

from . import params as P
from .states import rank, state_space
from .static_game import profit_table


# ===================================================================================== the model's closed forms
def gain_invest(dW, par, xp=np):
    """Investment from the gain DeltaW = W(1) - W(0) of a success, equation (x) in the package's form.
    Returns (x, rho): x = max{0, (sqrt(beta a DeltaW) - 1) / a} and the success probability rho = rho(x). The deep
    learning method passes its fitted Delta W-hat here directly, so W(0) + Delta W is never rounded in float32."""
    pos = dW > 0
    r = xp.where(pos, 1.0 / (par.beta * par.a * xp.where(pos, dW, 1.0)), 1.0)
    r = xp.clip(r, P.R_FLOOR, 1.0)
    rho = 1.0 - xp.sqrt(r)
    return rho / (par.a - par.a * rho), rho


def invest(W1, W0, par, xp=np):
    """Investment from the two continuation values, equation (x) in the package's form: `gain_invest` at
    DeltaW = W1 - W0. Returns (x, rho)."""
    return gain_invest(W1 - W0, par, xp)


def stay_value(profit, W1, W0, par, xp=np):
    """The value of staying, pi(omega, s) + max_x [-x + beta (W(0) + rho(x) DeltaW)] (equation (bellman) before the
    max with phi), and the optimal investment. Returns (v, x)."""
    x, rho = invest(W1, W0, par, xp)
    return profit - x + par.beta * (W1 * rho + W0 * (1.0 - rho)), x


def exit_cascade(v, occupied, phi, xp=np):
    """Exit decisions chi (S, K + 1) from the values of staying v (S, K + 1), equation (chi) with the package's
    order: a firm exits if staying is worth at most phi on its level or on any higher level of its state."""
    raw = occupied & (v <= phi)
    return occupied & (xp.cumsum(raw[:, ::-1], axis=1)[:, ::-1] > 0)


def rho_of(x, par, xp=np):
    """Success probability rho(x) = a x / (1 + a x), equation (rho)."""
    return par.a * x / (1.0 + par.a * x)


# ===================================================================================== solutions
@dataclass
class Solution:
    """Values and policies on every state vector of the table with at most Nbar firms (see states.py for the layout).

    V      (S, K + 1) value V(omega, s) before the exit decision; column 0 = phi; NaN where s_omega = 0
    x      (S, K + 1) investment x(omega, s) (0 for a firm that exits)
    exit   (S, K + 1) exit decision chi(omega, s)
    entry  (S,)       entry decision lambda(s) at s read as a post-exit state (False where n(s) = Nbar)
    """
    Nbar: int
    par: P.Params
    V: np.ndarray
    x: np.ndarray
    exit: np.ndarray
    entry: np.ndarray
    info: dict = field(default_factory=dict)

    @property
    def space(self):
        return state_space(self.Nbar, self.par.K)


def initial_values(Nbar, par, prev=None):
    """Starting values of the cap Nbar, as Pakes and McGuire start them (eql_ma.m).

    Without a previous solution: V = 1 + 0.1 (i + 1) at the state with index i, x = 0 (the package's start; the
    package also gives empty slots this value, so only its first iteration differs from ours).
    From the solution `prev` with one firm fewer: a state with fewer than Nbar firms takes its own values; at a
    state with Nbar firms, the firm on omega takes its value at the state without its lowest rival. (The package
    drops the lowest slot, or the second lowest for the firm in the lowest slot, which is the same rule.)"""
    sp = state_space(Nbar, par.K)
    occ = sp.occupied
    V, x = sp.empty_table(), sp.empty_table()
    if prev is None:
        V[:] = np.where(occ, 1.0 + 0.1 * (np.arange(sp.S) + 1.0)[:, None], np.nan)
        x[occ] = 0.0
    else:
        assert prev.Nbar == Nbar - 1
        own, s = sp.row_level, sp.s[sp.row_state].astype(np.int64)
        small = s.copy()
        full = sp.n[sp.row_state] == Nbar
        rivals = s[full].copy()
        rivals[np.arange(len(rivals)), own[full]] -= 1
        lowest = np.argmax(rivals[:, 1:] > 0, axis=1) + 1                   # lowest level with a rival
        small[np.nonzero(full)[0], lowest] -= 1
        j = prev.space.index(small)
        V[sp.row_state, own] = prev.V[j, own]
        x[sp.row_state, own] = prev.x[j, own]
    V[:, 0] = par.phi
    chi = exit_cascade(V, occ, par.phi)
    return V, x, chi


# ===================================================================================== the successor index (tables)
@dataclass(frozen=True, eq=False)
class SuccessorTable:
    """Every successor of every state vector (omega, s) when no rival exits (precomputed once per Nbar).

    The rivals of row r = (omega, s) are s - e_omega. They form G <= Nbar - 1 groups, one per occupied level:
    lev (R, G) (0 = padding) and cnt (R, G). A combination c = 0..Q-1 (Q = 2^(Nbar-1)) of the rivals' success
    counts per group is a mixed-radix number with digits u[r, c, g] in 0..cnt; valid[r, c] marks the combinations
    that exist. idx[r, c, e, zeta, nu] is the index of the next industry state s' for entry outcome e, common shock
    zeta and own outcome nu. room[r] is False when the row's state already holds Nbar firms (no entrant fits).
    When rivals exit, the iteration reads the row of the post-exit state vector instead (equation (W): only the rivals
    that stay move on), so this one table serves every exit policy."""
    lev: np.ndarray
    cnt: np.ndarray
    u: np.ndarray
    valid: np.ndarray
    idx: np.ndarray
    room: np.ndarray
    own_next: np.ndarray        # (K + 1, 2, 2): omega' = min(max(omega + nu - zeta, 0), K) for [omega, zeta, nu]
    entrant_row: np.ndarray     # (S,) row of a firm on omega^e at s + e_{omega^e}; -1 where n(s) = Nbar


def _shift(pre, zeta, K):
    """Apply the common shock to pre-shock counts on levels 0..K+1: zeta = 1 moves every firm down one level (level
    1 -> 0 = gone, K + 1 -> K); zeta = 0 keeps a firm that stepped above K on K. Returns counts on levels 0..K."""
    if zeta:
        out = pre[..., 1:].copy()
    else:
        out = pre[..., :K + 1].copy()
        out[..., K] += pre[..., K + 1]
    out[..., 0] = 0
    return out


def rival_groups(rivals, G, xp=np):
    """The occupied levels of rival counts (B, K + 1), lowest first, padded with level 0: (lev, cnt), each (B, G)."""
    occ = rivals[:, 1:] > 0
    lev = xp.argsort(~occ, axis=1, stable=True)[:, :G] + 1
    cnt = xp.take_along_axis(rivals, lev, axis=1)
    return xp.where(cnt > 0, lev, 0), cnt


def success_digits(cnt, Q, xp=np):
    """Every combination of success counts u_g in 0..cnt_g (mixed radix): digits (B, Q, G) and valid (B, Q)."""
    radix = cnt + 1
    stride = xp.cumprod(xp.concatenate([xp.ones_like(radix[:, :1]), radix[:, :-1]], axis=1), axis=1)
    m = xp.arange(Q)
    u = (m[None, :, None] // stride[:, None, :]) % radix[:, None, :]
    return u, m[None, :] < radix.prod(axis=1)[:, None]


@lru_cache(maxsize=8)     # caps 1 to 6 and a few more: the cap loop to Nbar = 6 builds each index once
def successor_table(Nbar, K, omega_e, chunk=4096):
    """Build the SuccessorTable of the cap Nbar (NumPy, cached)."""
    sp = state_space(Nbar, K)
    R, G, Q = sp.R, max(Nbar - 1, 1), 2 ** (Nbar - 1)
    own = sp.row_level
    rivals = sp.s[sp.row_state].astype(np.int64)
    rivals[np.arange(R), own] -= 1
    lev, cnt = rival_groups(rivals, G)
    room = sp.n[sp.row_state] < Nbar
    idx = np.empty((R, Q, 2, 2, 2), dtype=np.int32)
    u = np.empty((R, Q, G), dtype=np.int8)
    valid = np.empty((R, Q), dtype=bool)
    for a in range(0, R, chunk):
        b = min(a + chunk, R)
        u[a:b], valid[a:b] = success_digits(cnt[a:b], Q)
        rr = np.arange(b - a)[:, None]
        cc = np.arange(Q)[None, :]
        pre = np.zeros((b - a, Q, K + 2), dtype=np.int8)             # rivals after their outcomes, before the shock
        pre[..., :K + 1] = rivals[a:b, None, :]
        for g in range(G):
            pre[rr, cc, lev[a:b, g][:, None]] -= u[a:b, :, g]
            pre[rr, cc, lev[a:b, g][:, None] + 1] += u[a:b, :, g]
        pre[..., 0] = 0
        for e in (0, 1):
            for nu in (0, 1):
                full = pre.copy()
                full[rr, cc, own[a:b, None] + nu] += 1                    # the own firm, before the shock
                if e:
                    full[..., omega_e] += room[a:b, None]                  # the entrant, if it fits
                for zeta in (0, 1):
                    idx[a:b, :, e, zeta, nu] = rank(_shift(full, zeta, K), sp.T)
    lev_ = np.arange(K + 1)[:, None, None]
    own_next = np.clip(lev_ + np.arange(2)[None, None, :] - np.arange(2)[None, :, None], 0, K)
    ent = np.full(sp.S, -1, dtype=np.int64)
    open_ = sp.n < Nbar
    s_e = sp.s[open_].astype(np.int64)
    s_e[:, omega_e] += 1
    ent[open_] = sp.rowid[sp.index(s_e), omega_e]
    out = SuccessorTable(lev=lev, cnt=cnt, u=u, valid=valid, idx=idx, room=room,
                         own_next=own_next, entrant_row=ent)
    for v in out.__dict__.values():
        v.setflags(write=False)
    return out


def binomial_weights(cnt, u, rho, valid, nmax, xp=np):
    """Probability of each combination of success counts: prod_g C(cnt_g, u_g) rho_g^u_g (1 - rho_g)^(cnt_g - u_g),
    the bracket of equation (W). cnt, rho (B, G); u (B, Q, G); valid (B, Q); nmax >= every count. Returns (B, Q)."""
    C = xp.asarray(_binom_table(nmax), dtype=rho.dtype)          # float32 weights for float32 rho
    n = cnt[:, None, :]
    r = rho[:, None, :]
    term = C[n, u] * r ** u * (1.0 - r) ** (n - u)
    return xp.prod(term, axis=2) * valid


@lru_cache(maxsize=8)
def _binom_table(nmax):
    return np.array([[comb(n, k) for k in range(nmax + 1)] for n in range(nmax + 1)], dtype=np.float64)


# ===================================================================================== one iteration in NumPy
@dataclass(frozen=True, eq=False)
class Table:
    """What an iteration at cap Nbar needs besides the values and policies: the states, the profits, the successors."""
    Nbar: int
    par: P.Params
    profit: np.ndarray
    succ: SuccessorTable

    @property
    def space(self):
        return state_space(self.Nbar, self.par.K)


def make_table(Nbar, par, successors=True):
    """Profits and (optionally) the successor index at cap Nbar."""
    succ = successor_table(Nbar, par.K, par.omega_e) if successors else None
    return Table(Nbar=Nbar, par=par, profit=profit_table(Nbar, par), succ=succ)


def entry_numpy(V, x, tab):
    """Entry decisions lambda(s) at every state read as a post-exit state, equations (Ve) and (lambda).
    The entrant sits on omega^e and does not invest; the incumbents of s invest x(l, s), do not exit, and no
    further firm enters. Returns (lambda (S,) bool, V^e (S,), NaN where n(s) = Nbar)."""
    par, sp, sc = tab.par, tab.space, tab.succ
    lam = np.zeros(sp.S, dtype=bool)
    Ve = np.full(sp.S, np.nan)
    i = np.nonzero(sc.entrant_row >= 0)[0]
    r = sc.entrant_row[i]
    rho = np.where(sp.occupied[i], rho_of(np.nan_to_num(x[i]), par), 0.0)
    w = binomial_weights(sc.cnt[r], sc.u[r], np.take_along_axis(rho, sc.lev[r], 1), sc.valid[r], tab.Nbar)
    Vn = V[sc.idx[r, :, 0, :, 0], sc.own_next[par.omega_e, :, 0][None, None, :]]                  # (B, Q, zeta)
    Ve[i] = par.beta * np.einsum('bq,bqz,z->b', w, Vn, np.array([1.0 - par.delta, par.delta]))
    lam[i] = Ve[i] >= par.phi_e
    return lam, Ve


def post_exit_rows(s, own, chi_rows, T, xp=np):
    """For state vectors (own, s) under the exit policy chi_rows (B, K + 1) of their state:
    the post-exit state s^x of the policy (the own firm excluded if its policy is to exit), which decides entry,
    and the post-exit state s~ = s^x + e_own of the own firm when it stays, whose rivals move on (equation (W)).
    Returns (index of s^x, index of s~)."""
    post = xp.where(chi_rows, 0, s)
    own_out = xp.take_along_axis(chi_rows, own[:, None], axis=1)[:, 0]
    tilde = post + (own_out[:, None] & (xp.arange(s.shape[1])[None, :] == own[:, None]))
    return rank(post, T, xp), rank(tilde, T, xp)


def iteration_numpy(V, x, chi, tab, chunk=16384):
    """One iteration of the conventional method on the whole table (NumPy). Returns (V', x', chi', lambda, info)."""
    par, sp, sc = tab.par, tab.space, tab.succ
    lam, Ve = entry_numpy(V, x, tab)
    v_new, x_new = sp.empty_table(), sp.empty_table()
    W = np.empty((sp.R, 2))
    zeta_p = np.array([1.0 - par.delta, par.delta])
    for a in range(0, sp.R, chunk):
        rows = slice(a, min(a + chunk, sp.R))
        i, own = sp.row_state[rows], sp.row_level[rows]
        s = sp.s[i].astype(np.int64)
        j_post, j_tilde = post_exit_rows(s, own, chi[i], sp.T)
        rt = sp.rowid[j_tilde, own]                                       # the firm's row when it stays
        lam_r = lam[j_post] & sc.room[rt]                                 # an entrant, if one comes and fits
        rho = np.where(sp.occupied[i], rho_of(np.nan_to_num(x[i]), par), 0.0)   # rivals invest x(l, s)
        w = binomial_weights(sc.cnt[rt], sc.u[rt], np.take_along_axis(rho, sc.lev[rt], 1), sc.valid[rt], tab.Nbar)
        Vn = V[sc.idx[rt], sc.own_next[own][:, None, None, :, :]]          # (B, Q, e, zeta, nu)
        pe = np.stack([1.0 - lam_r, lam_r.astype(float)], 1)               # (B, e)
        Wr = np.einsum('bq,bqezn,be,z->bn', w, Vn, pe, zeta_p)             # [W(0), W(1)]
        W[rows] = Wr
        v, xx = stay_value(tab.profit[i, own], Wr[:, 1], Wr[:, 0], par)
        v_new[i, own], x_new[i, own] = v, xx
    chi_new = exit_cascade(v_new, sp.occupied, par.phi)
    V_out = np.where(chi_new, par.phi, v_new)
    V_out[:, 0] = par.phi
    x_out = np.where(chi_new, 0.0, x_new)
    return V_out, x_out, chi_new, lam, dict(W=W, Ve=Ve)


# ===================================================================================== the Bellman step in JAX
def table_value_fn(V, Nbar, K):
    """V(omega', s') read from a value table V (S, K + 1) by the index of s' (JAX, traceable)."""
    T = jnp.asarray(state_space(Nbar, K).T)
    Vt = jnp.asarray(V)

    def value_fn(own, s):
        return Vt[rank(s, T, jnp), own]
    return value_fn


def successors(own, s, x_lev, exit_lev, lam, par, Nbar):
    """Every successor of the state vectors (own (B,), s (B, K + 1)) when the firm stays, equation (W) (JAX).

    Rivals on level l exit if exit_lev[:, l] and otherwise invest x_lev[:, l] (the policies at s); lam (B,) is the
    entry probability at the post-exit state that decides entry. The successor state places every firm on its next
    level, drops firms that reach level 0 and adds an entrant on omega^e - zeta. Returns (own_next (B, L, 2),
    s_next (B, L, 2, K + 1), w (B, L)) with L = 4 Q: Q combinations of the rivals' success counts times the entry
    outcome e and the shock zeta; the last axis of own_next and s_next is the own outcome nu = 0, 1."""
    K, G, Q = par.K, max(Nbar - 1, 1), 2 ** (Nbar - 1)
    B = s.shape[0]
    lv = jnp.arange(K + 1)
    s = jnp.asarray(s, jnp.int32)
    own = jnp.asarray(own, jnp.int32)
    stay = jnp.where(exit_lev, 0, s - (lv[None, :] == own[:, None]))              # rivals that stay, n_l
    rho = jnp.where(stay > 0, rho_of(jnp.where(stay > 0, x_lev, 0.0), par, jnp), 0.0)
    lev, cnt = rival_groups(stay, G, jnp)
    u, valid = success_digits(cnt, Q, jnp)
    w = binomial_weights(cnt, u, jnp.take_along_axis(rho, lev, axis=1), valid, Nbar, jnp)    # (B, Q)
    one = jax.nn.one_hot
    moved = jnp.einsum('bqg,bgk->bqk', u, one(lev + 1, K + 2, dtype=jnp.int32) - one(lev, K + 2, dtype=jnp.int32))
    pre = jnp.pad(stay, ((0, 0), (0, 1)))[:, None, :] + moved
    room = stay.sum(1) + 1 < Nbar
    lam_eff = jnp.where(room, lam, 0.0)
    hs, os_, ws = [], [], []
    for e in (0, 1):
        for zeta in (0, 1):
            sn = []
            for nu in (0, 1):
                full = pre + one(own + nu, K + 2, dtype=jnp.int32)[:, None, :]
                if e:
                    full = full + (lam_eff > 0)[:, None, None] * one(par.omega_e, K + 2, dtype=jnp.int32)
                nxt = full[..., 1:] if zeta else full[..., :K + 1].at[..., K].add(full[..., K + 1])
                sn.append(nxt.at[..., 0].set(0))
            hs.append(jnp.stack(sn, axis=2))                                         # (B, Q, 2, K + 1)
            os_.append(jnp.broadcast_to(jnp.clip(own[:, None] + jnp.arange(2) - zeta, 0, K)[:, None, :], (B, Q, 2)))
            pz = par.delta if zeta else 1.0 - par.delta
            ws.append(w * (lam_eff if e else 1.0 - lam_eff)[:, None] * pz)
    return (jnp.concatenate(os_, axis=1), jnp.concatenate(hs, axis=1), jnp.concatenate(ws, axis=1))


def expect(value_fn, own_next, s_next, w, phi):
    """W(nu) = sum_l w_l V(omega'_l(nu), s'_l(nu)) for nu = 0, 1, with V(0, .) = phi. Returns (B, 2) = [W(0), W(1)]."""
    vals = jnp.where(own_next > 0, value_fn(jnp.maximum(own_next, 1), s_next), phi)
    return jnp.einsum('bl,bln->bn', w, vals)


def bellman(value_fn, own, s, x_lev, exit_lev, lam, profit, par, Nbar, successors=successors):
    """The right side of equation (bellman) at state vectors (own (B,), s (B, K + 1)), for any next-period value
    function value_fn(omega', s') (a table lookup or an NN) and the rivals' policies at s (see `successors`).
    `successors` enumerates the successor states (the default) or samples them (`expectations.sampled` with a key
    bound), with the same signature and return values. Returns dict(v: value of staying, x: investment, W0, W1);
    the caller takes max{phi, v} and the exit order."""
    own_n, s_n, w = successors(own, s, x_lev, exit_lev, lam, par, Nbar)
    W = expect(value_fn, own_n, s_n, w, par.phi)
    v, x = stay_value(profit, W[:, 1], W[:, 0], par, jnp)
    return dict(v=v, x=x, W0=W[:, 0], W1=W[:, 1])


def entry_value(value_fn, s_post, x_post, par, Nbar, successors=successors):
    """V^e(s^x) = beta E[V(omega^e - zeta, s'^e) | s^x], equation (Ve), at post-exit states s_post (B, K + 1) with
    n(s_post) < Nbar; the incumbents invest x_post (B, K + 1) and do not exit; the entrant does not invest.
    `successors` as in `bellman`."""
    B = s_post.shape[0]
    x_post = jnp.asarray(x_post)
    own = jnp.full((B,), par.omega_e, jnp.int32)
    s = jnp.asarray(s_post, jnp.int32) + jax.nn.one_hot(par.omega_e, par.K + 1, dtype=jnp.int32)[None, :]
    zero = jnp.zeros(s.shape, bool)
    own_n, s_n, w = successors(own, s, x_post, zero, jnp.zeros(B, x_post.dtype), par, Nbar)
    return par.beta * expect(value_fn, own_n, s_n, w, par.phi)[:, 0]


class JaxIteration:
    """One iteration of the conventional method in JAX on the table at cap Nbar.

    method="generic": every expectation goes through `bellman` and `entry_value` with the table lookup
    `table_value_fn` (the path the deep learning method reuses with an NN). method="fast": the expectations read
    the precomputed successor index of `successor_table`, as `iteration_numpy` does. State vectors are processed in
    chunks of `chunk` rows (jax.lax.map) to bound memory. The tables enter the compiled iteration as arguments, not as
    constants, so compiling is quick and the arrays are not copied into the program."""

    def __init__(self, tab, method="fast", chunk=4096):
        if method not in ("fast", "generic"):
            raise ValueError(method)
        self.method, self.chunk = method, int(chunk)
        self.par, self.Nbar, sp = tab.par, tab.Nbar, tab.space
        self.S, self.R = sp.S, sp.R
        rows = np.concatenate([np.arange(sp.R), np.zeros((-sp.R) % self.chunk, np.int64)])
        open_ = np.nonzero(sp.n < tab.Nbar)[0]
        self.nopen = len(open_)
        open_ = np.concatenate([open_, np.full((-len(open_)) % self.chunk, open_[0])])
        c = dict(s=sp.s.astype(np.int32), occ=sp.occupied, T=sp.T, row_state=sp.row_state, row_level=sp.row_level,
                 rowid=sp.rowid, profit=tab.profit, rows=rows.reshape(-1, self.chunk),
                 open=open_.reshape(-1, self.chunk))
        if method == "fast":
            sc = tab.succ
            c.update(lev=sc.lev, cnt=sc.cnt, u=sc.u, valid=sc.valid, idx=sc.idx, room=sc.room, own_next=sc.own_next,
                     entrant_row=sc.entrant_row)
        self.consts = {k: jnp.asarray(v) for k, v in c.items()}
        self._step = jax.jit(self._iteration)
        self._compiled = None

    def compile(self, V, x, chi):
        """Compile the iteration for tables shaped like (V, x, chi); returns the seconds it took."""
        t = time.perf_counter()
        self._compiled = self._step.lower(self.consts, jnp.asarray(V), jnp.asarray(x), jnp.asarray(chi)).compile()
        return time.perf_counter() - t

    def __call__(self, V, x, chi):
        """One iteration: (V, x, chi) -> (V', x', chi', lambda), all JAX arrays."""
        if self._compiled is None:
            self.compile(V, x, chi)
        return self._compiled(self.consts, V, x, chi)

    # ---------------------------------------------------------------------------------------------------------
    def _iteration(self, c, V, x, chi):
        par = self.par
        S, K1 = c['s'].shape
        xz = jnp.where(c['occ'], x, 0.0)
        # entry decisions at every state with fewer than Nbar firms, equations (Ve) and (lambda)
        Ve = jax.lax.map(lambda i: self._entry_chunk(c, V, xz, i), c['open']).reshape(-1)[:self.nopen]
        lam = jnp.zeros(S, bool).at[c['open'].reshape(-1)[:self.nopen]].set(Ve >= par.phi_e)
        # value of staying and investment of every state vector, equations (W), (x) and (bellman)
        v_r, x_r = jax.lax.map(lambda r: self._row_chunk(c, V, xz, chi, lam, r), c['rows'])
        rs, rl = c['row_state'], c['row_level']
        v_new = jnp.full((S, K1), jnp.nan).at[rs, rl].set(v_r.reshape(-1)[:self.R])
        x_new = jnp.full((S, K1), jnp.nan).at[rs, rl].set(x_r.reshape(-1)[:self.R])
        # exit with the package's order, equation (chi)
        chi_new = exit_cascade(v_new, c['occ'], par.phi, jnp)
        V_out = jnp.where(chi_new, par.phi, v_new).at[:, 0].set(par.phi)
        return V_out, jnp.where(chi_new, 0.0, x_new), chi_new, lam

    def _entry_chunk(self, c, V, xz, i):
        par, Nbar = self.par, self.Nbar
        if self.method == "generic":
            return entry_value(table_value_fn(V, Nbar, par.K), c['s'][i], xz[i], par, Nbar)
        r = c['entrant_row'][i]
        rho = jnp.where(c['occ'][i], rho_of(xz[i], par, jnp), 0.0)
        w = binomial_weights(c['cnt'][r], c['u'][r], jnp.take_along_axis(rho, c['lev'][r], 1), c['valid'][r],
                             Nbar, jnp)
        Vn = V[c['idx'][r, :, 0, :, 0], c['own_next'][par.omega_e, :, 0][None, None, :]]
        return par.beta * jnp.einsum('bq,bqz,z->b', w, Vn, jnp.array([1.0 - par.delta, par.delta]))

    def _row_chunk(self, c, V, xz, chi, lam, r):
        par, Nbar = self.par, self.Nbar
        i, own = c['row_state'][r], c['row_level'][r]
        s = c['s'][i]
        j_post, j_tilde = post_exit_rows(s, own, chi[i], c['T'], jnp)
        profit = c['profit'][i, own]
        if self.method == "generic":
            out = bellman(table_value_fn(V, Nbar, par.K), own, s, xz[i], chi[i], lam[j_post].astype(float),
                          profit, par, Nbar)
            return out['v'], out['x']
        rt = c['rowid'][j_tilde, own]
        lam_r = (lam[j_post] & c['room'][rt]).astype(float)
        rho = jnp.where(c['occ'][i], rho_of(xz[i], par, jnp), 0.0)
        w = binomial_weights(c['cnt'][rt], c['u'][rt], jnp.take_along_axis(rho, c['lev'][rt], 1), c['valid'][rt],
                             Nbar, jnp)
        Vn = V[c['idx'][rt], c['own_next'][own][:, None, None, :, :]]
        pe = jnp.stack([1.0 - lam_r, lam_r], 1)
        Wr = jnp.einsum('bq,bqezn,be,z->bn', w, Vn, pe, jnp.array([1.0 - par.delta, par.delta]))
        return stay_value(profit, Wr[:, 1], Wr[:, 0], par, jnp)


# ===================================================================================== the method: one cap and the cap loop
def solve(Nbar, par=None, tol=P.TOL, start=None, backend="numpy", maxit=P.MAXIT, tab=None, verbose=False,
          jax_method="fast", chunk=None):
    """Value function iteration at cap Nbar until the sup-norm change of the values falls below tol.

    start: None (the package's start), a Solution with Nbar - 1 firms (the cap loop), or a tuple (V, x, chi).
    backend: "numpy" or "jax". Returns a Solution whose info holds the iteration count, the sup-norm history and timings
    (setup, compile and solve seconds)."""
    par = par or P.params()
    t0 = time.perf_counter()
    if tab is None:
        tab = make_table(Nbar, par, successors=(backend == "numpy" or jax_method == "fast"))
    if isinstance(start, tuple):
        V, x, chi = (np.array(a) for a in start)
    else:
        V, x, chi = initial_values(Nbar, par, start)
    occ = tab.space.occupied
    info = dict(backend=backend, tol=tol, setup_s=time.perf_counter() - t0, compile_s=0.0)
    if backend == "jax":
        kw = {} if chunk is None else dict(chunk=chunk)
        iteration = JaxIteration(tab, method=jax_method, **kw)
        Vj, xj, chij = jnp.asarray(V), jnp.asarray(x), jnp.asarray(chi)
        info['compile_s'] = iteration.compile(Vj, xj, chij)
    sup_hist, sec_hist = [], []
    lam = None
    t_solve = time.perf_counter()
    for it in range(maxit):
        ts = time.perf_counter()
        if backend == "numpy":
            V2, x2, chi2, lam, _ = iteration_numpy(V, x, chi, tab)
            sup = float(np.max(np.abs(V2 - V)[occ]))
            V, x, chi = V2, x2, chi2
        else:
            V2, x2, chi2, lam = iteration(Vj, xj, chij)
            sup = float(jnp.max(jnp.where(jnp.asarray(occ), jnp.abs(V2 - Vj), 0.0)))
            Vj, xj, chij = V2, x2, chi2
        sec_hist.append(time.perf_counter() - ts)
        sup_hist.append(sup)
        if verbose and (it % 10 == 0 or sup < tol):
            print(f"Nbar={Nbar} iteration {it + 1}: sup |dV| = {sup:.3e} ({sec_hist[-1]:.2f} s)", flush=True)
        if sup < tol:
            break
    if backend == "jax":
        V, x, chi, lam = (np.asarray(a) for a in (Vj, xj, chij, lam))
    info.update(iterations=len(sup_hist), converged=bool(sup_hist[-1] < tol), sup_hist=sup_hist, sec_hist=sec_hist,
                solve_s=time.perf_counter() - t_solve, s_per_iteration=float(np.median(sec_hist)))
    return Solution(Nbar=Nbar, par=par, V=V, x=x, exit=np.asarray(chi, bool), entry=np.asarray(lam, bool), info=info)


def solve_caps(Nbar_max, par=None, tol=P.TOL, backend="numpy", verbose=False, **kw):
    """The cap loop of Pakes and McGuire: solve Nbar = 1, 2, ..., Nbar_max, each from the solution with one firm
    fewer. Returns the list of solutions (index Nbar - 1)."""
    out, prev = [], None
    for N in range(1, Nbar_max + 1):
        prev = solve(N, par, tol=tol, start=prev, backend=backend, verbose=verbose, **kw)
        out.append(prev)
        if verbose:
            i = prev.info
            print(f"cap {N}: {i['iterations']} iterations, {i['solve_s']:.2f} s, converged={i['converged']}",
                  flush=True)
    return out
