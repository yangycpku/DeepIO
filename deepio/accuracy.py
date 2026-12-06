"""Accuracy of an NN solution: the gap to the exact MPE (criterion A), the Bellman residual (criterion B) and the
exploitability (criterion C), in the units of the paper (Section 2.5, paragraph "Accuracy"; Appendix "Accuracy
Measures").

Distributions. mu* and mu-hat are the long-run distributions of firm-periods (one active firm in one period) over
state vectors under the exact MPE and under the NN policies: 10 paths of 10,000 periods after 1,000 burn-in periods,
from one firm on the entry level, with coupled random numbers (`simulate.simulate(coupled=True)`), so both use the
same draws, as in the research code of the paper. A distribution mu is an (S, K + 1) table of weights
summing to one.

Statistics (equations (H) and (erel) of the paper). For y with benchmark y* and a distribution mu,
    H(y, y*; mu) = 100 E_mu |y - y*| / E_mu |y*|            (percent of the mean),
    e_rel = |y - y*| / max{|y*|, f},  f = 0.01 E_mu |y*|,
with the 99th and 99.9th percentiles of e_rel over firm-periods (p99, p99.9), and the largest e_rel over the visited
set, the smallest set of state vectors that holds 99.9 percent of mu's mass.

  A  the gap to the exact MPE: values, investment, exit and entry decisions (criterion (i) of the paper).
  B  the Bellman residual |B V-hat - V-hat|, with B V-hat the right side of equation (bellman) when the rivals and
     the potential entrant follow the NN policies and the firm maximizes over its own investment and exit; it needs
     no exact solution (criterion (ii); Appendix "Accuracy Measures").
  C  the exploitability e = V^BR - V^pi-hat: the gain of an incumbent's best unilateral deviation against rivals who
     follow the NN policies; V^pi-hat is the value of following the NN policies, never V-hat (criterion (iii);
     Appendix "Accuracy Measures").

All three run in float64. Every comparison with a threshold goes through `checks.report(kind="statistical")`, which
prints the value, the threshold and PASS or FAIL, and raises only under DEEPIO_STRICT=1.
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import checks, simulate
from . import conventional as C
from . import dl
from . import expectations as E
from . import nn
from .states import rank, state_space

F64 = jnp.float64
MARGIN_PCT = 0.045          # decisions whose exact margin is below 0.045 percent of E_mu* V* are near indifference
                            # (the paper's paragraph "Accuracy" after its accuracy table)

# Bounds for tests at every state: the largest values of three runs of the research code of the paper times 1.5 (2 for
# H_C), in percent for H and in investment units for E|x-hat - x*|. Nbar = 4, 5: H_B and H_C under mu*; Nbar = 6: under
# mu-hat.
THRESHOLDS = {
    4: dict(H_A=0.041, Ex=1.0e-3, H_B=0.025, H_C=1.2e-4, shares=0.7),
    5: dict(H_A=0.16, Ex=2.9e-3, H_B=0.056, H_C=8.8e-4, shares=0.7),
    6: dict(H_A=0.116, p99_A=1.07, Ex=2.25e-3, H_B=0.066, H_C=6.4e-4, shares=0.7),
}


# ===================================================================================================== distributions
def visits(sol, T=10000, paths=10, burn=1000, seed=0):
    """Periods spent in each industry state (S,) by `paths` coupled simulations of T periods after `burn`."""
    sim = simulate.simulate(sol, T=T, paths=paths, seed=seed, burn=burn, record_states=True, coupled=True)
    sp = sol.space
    return np.bincount(sp.index(sim["states"].reshape(-1, sol.par.K + 1).astype(np.int64)), minlength=sp.S)


def firm_periods(sol, T=10000, paths=10, burn=1000, seed=0):
    """mu (S, K + 1): the share of firm-periods at each state vector (Appendix "Accuracy Measures")."""
    cnt = visits(sol, T, paths, burn, seed).astype(float)
    mu = cnt[:, None] * sol.space.s.astype(float)
    mu[:, 0] = 0.0
    return mu / mu.sum()


def period_weights(mu, sp):
    """Shares of periods (S,) behind a firm-period distribution mu (states with at least one firm)."""
    p = np.where(sp.n > 0, mu.sum(1) / np.maximum(sp.n, 1), 0.0)
    return p / p.sum()


# ===================================================================================================== statistics
def H(y, ystar, mu):
    """H(y, y*; mu) = 100 E_mu |y - y*| / E_mu |y*| (percent), over entries with mu > 0 (equation (H))."""
    m = np.asarray(mu) > 0
    w = np.asarray(mu)[m]
    return float(100.0 * (w * np.abs(np.asarray(y)[m] - np.asarray(ystar)[m])).sum() / (w * np.abs(np.asarray(ystar)[m])).sum())


def wquantile(v, w, q):
    """The weighted q-quantile of v under weights w."""
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return float(v[o][min(np.searchsorted(cw, q * cw[-1]), len(v) - 1)])


def visited_set(mu, mass=0.999):
    """Boolean mask of the smallest set of entries holding `mass` of mu, entries taken in order of weight."""
    w = np.asarray(mu, float).ravel()
    o = np.argsort(-w, kind="stable")
    cw = np.cumsum(w[o])
    k = int(np.searchsorted(cw, mass * cw[-1])) + 1
    out = np.zeros(w.size, bool)
    out[o[:k]] = True
    return out.reshape(np.shape(mu)) & (np.asarray(mu) > 0)


def tails(y, ystar, mu, mass=0.999):
    """p99 and p99.9 of e_rel under mu, the largest e_rel over the visited set (size, smallest weight, mass) and
    the floor f = 0.01 E_mu |y*| (equation (erel))."""
    mu = np.asarray(mu, float)
    m = mu > 0
    f = 0.01 * float((mu[m] * np.abs(ystar[m])).sum() / mu[m].sum())
    e = np.abs(np.asarray(y)[m] - np.asarray(ystar)[m]) / np.maximum(np.abs(np.asarray(ystar)[m]), f)
    vis = visited_set(mu, mass)
    ev = np.abs(np.asarray(y)[vis] - np.asarray(ystar)[vis]) / np.maximum(np.abs(np.asarray(ystar)[vis]), f)
    return dict(p99=wquantile(e, mu[m], 0.99), p999=wquantile(e, mu[m], 0.999), max_visited=float(ev.max()),
                visited_size=int(vis.sum()), visited_min_weight=float(mu[vis].min() / mu.sum()),
                visited_mass=float(mu[vis].sum() / mu.sum()), floor=f)


# ===================================================================================================== exact margins
@partial(jax.jit, static_argnames=("par", "Nbar", "block"))
def _table_W(V, dec, states, own, state, profit64, par, Nbar, block):
    vf = C.table_value_fn(V, Nbar, par.K)
    return dl._blocked(lambda o, i, k: dl.targets(vf, dec, states, o, i, profit64, par, Nbar), (own, state), block,
                       jax.random.PRNGKey(0))


@partial(jax.jit, static_argnames=("par", "Nbar", "block"))
def _table_Ve(V, s_post, x_post, par, Nbar, block):
    vf = C.table_value_fn(V, Nbar, par.K)
    return dl._blocked(lambda sp_, xp_, k: C.entry_value(vf, sp_, xp_, par, Nbar), (s_post, x_post), block,
                       jax.random.PRNGKey(0))


def stay_values(sol, max_evals=dl.MAX_EVALS):
    """The values of staying v(omega, s) (S, K + 1) and the entrant's values V^e(s) (S,) of a table solution, from
    one generic Bellman step on its values and policies (float64): the margins |v - phi| and |V^e - phi^e| of its
    exit and entry decisions."""
    sp, par, Nbar = sol.space, sol.par, sol.Nbar
    block = max(1, max_evals // (2 * 4 * 2 ** max(Nbar - 1, 0)))
    S = jnp.asarray(sp.s, jnp.int32)
    dec = decisions_from_table(sol, sp.s)
    prof = dl.profit_from_table(Nbar, par, F64)
    W0, W1 = _table_W(jnp.asarray(sol.V), dec, S, jnp.asarray(sp.row_level, jnp.int32),
                      jnp.asarray(sp.row_state, jnp.int32), prof, par, Nbar, block)
    v, _ = C.stay_value(dl._profit_np(Nbar, par)[sp.row_state, sp.row_level], np.asarray(W1), np.asarray(W0), par)
    v_stay = sp.empty_table()
    v_stay[sp.row_state, sp.row_level] = v
    Ve = np.full(sp.S, np.nan)
    open_ = np.nonzero(sp.n < Nbar)[0]
    xz = np.where(sol.exit, 0.0, np.nan_to_num(sol.x))
    Ve[open_] = np.asarray(_table_Ve(jnp.asarray(sol.V), S[open_], jnp.asarray(xz[open_]), par, Nbar, block))
    return v_stay, Ve


# ===================================================================================================== criterion A
def criterion_A(sol_nn, sol_exact, mu_star, mu_hat=None, exact_margins=None, verbose=False):
    """The gap to the exact MPE (criterion (i) of the paper), on tables with x-hat = 0 where chi-hat = 1:
    H(V-hat, V*; mu*) and H(V-hat, V*; mu-hat); p99 and p99.9 of e_rel under mu*, the largest e_rel over the visited
    set and over all states (printed, never asserted); E_mu*|x-hat - x*| next to E_mu* x*, the largest |x-hat - x*|
    on the visited set next to the range of x* there; the exit mismatch share of firm-periods and the entry mismatch
    share of periods with n(s^x) < Nbar, with the exact margins |v* - phi| and |V^e* - phi^e| at the mismatches in
    percent of E_mu* V* and the number of mismatches beyond 0.045 percent (MARGIN_PCT) on the visited sets;
    nonmonotone_exit of the NN tables and the forced exits of the package's exit rule on the visited set, with H_A
    under the package's rule when either is nonzero; `checks.package_rules` of the NN tables (with the exit order at
    Nbar <= 5). exact_margins: (v_stay, Ve) of `stay_values(sol_exact)`."""
    sp, par = sol_exact.space, sol_exact.par
    occ = sp.occupied
    mu = np.where(occ, mu_star, 0.0)
    Vn, Ve_ = np.where(occ, sol_nn.V, 0.0), np.where(occ, sol_exact.V, 0.0)
    EV = float((mu * Ve_).sum() / mu.sum())
    out = dict(EV_star=EV, H_V_star=H(Vn, Ve_, mu))
    if mu_hat is not None:
        out["H_V_hat"] = H(Vn, Ve_, np.where(occ, mu_hat, 0.0))
    out.update({f"V_{k}": v for k, v in tails(Vn, Ve_, mu).items()})
    out["V_max_all"] = float(np.max(np.abs(Vn - Ve_)[occ] / np.maximum(np.abs(Ve_[occ]), out["V_floor"])))
    xn, xs = np.where(occ, np.nan_to_num(sol_nn.x), 0.0), np.where(occ, np.nan_to_num(sol_exact.x), 0.0)
    vis = visited_set(mu)
    out.update(Ex_gap=float((mu * np.abs(xn - xs)).sum()), Ex_star=float((mu * xs).sum()),
               x_max_visited=float(np.abs(xn - xs)[vis].max()), x_range_visited=[float(xs[vis].min()),
                                                                                 float(xs[vis].max())])
    # exit decisions
    v_stay, Ve_star = exact_margins if exact_margins is not None else stay_values(sol_exact)
    unit = MARGIN_PCT / 100.0 * EV
    mis_x = occ & (sol_nn.exit != sol_exact.exit)
    marg_x = np.abs(v_stay - par.phi)
    out.update(exit_mis_share=float(mu[mis_x].sum()), exit_mis_visited=int((mis_x & vis).sum()),
               exit_mis_beyond=int((mis_x & vis & (marg_x > unit)).sum()),
               exit_margin_max_pct=float(100 * marg_x[mis_x & vis].max() / EV) if (mis_x & vis).any() else 0.0)
    # entry decisions at the exact post-exit states, weighted by periods
    p = period_weights(mu, sp)
    j = sp.index(np.where(sol_exact.exit, 0, sp.s.astype(np.int64)))
    p_post = np.bincount(j, weights=p, minlength=sp.S) * (sp.n < sol_exact.Nbar)
    mis_e = (sol_nn.entry != sol_exact.entry) & (p_post > 0)
    vis_e = visited_set(p_post)
    marg_e = np.abs(Ve_star - par.phi_e)
    out.update(entry_mis_share=float(p_post[mis_e].sum() / p_post.sum()), entry_mis_visited=int((mis_e & vis_e).sum()),
               entry_mis_beyond=int((mis_e & vis_e & (np.nan_to_num(marg_e) > unit)).sum()),
               entry_margin_max_pct=float(100 * np.nanmax(marg_e[mis_e & vis_e]) / EV) if (mis_e & vis_e).any()
               else 0.0)
    out["mis_beyond"] = out["exit_mis_beyond"] + out["entry_mis_beyond"]
    # exit sets that are not lower sets of levels (per-level exit against the package's cascade), and the forced exits
    # of the package's rule on the visited set: state vectors whose value of staying (the NN's closed form) exceeds
    # phi but which the cascade makes exit because a higher level of their state exits
    vn = sol_nn.info.get("v_stay")
    if vn is not None:
        casc = C.exit_cascade(np.where(occ, vn, np.inf), occ, par.phi)
        nonmono = (casc != sol_nn.exit).any(1)
        forced = casc & occ & (np.nan_to_num(vn, nan=-np.inf) > par.phi)
        out["nonmonotone_exit_visited"] = int((nonmono & vis.any(1)).sum())
        out["forced_exits_visited"] = int((forced & vis).sum())
        if out["nonmonotone_exit_visited"] > 0 or out["forced_exits_visited"] > 0:
            Vc = np.where(casc, par.phi, np.where(occ, vn, 0.0))
            out["H_V_star_cascade"] = H(np.where(occ, Vc, 0.0), Ve_, mu)
    # the package's rules over all state vectors; the exit order needs one iteration on the table from V-hat, which is
    # cheap at Nbar <= 5 (about 7 s at Nbar = 5 on the M1 Max) and needs the successor table at Nbar = 6 (about a
    # minute)
    out["package_rules"] = checks.package_rules(sol_nn, exit_order=sol_nn.Nbar <= 5)
    if verbose:
        print(f"criterion A: H(V-hat, V*; mu*) = {out['H_V_star']:.4f} percent, p99 {100 * out['V_p99']:.3f} percent, "
              f"E|x-hat - x*| = {out['Ex_gap']:.2e} (E x* = {out['Ex_star']:.3f}), decision mismatches beyond the "
              f"margin on the visited set: {out['mis_beyond']}")
    return out


# ===================================================================================================== NN tables
def table_continuation(W0, dW, Nbar, K):
    """W_fn reading W0 and dW tables (S, K + 1) by the index of s (float64 tables give float64 values)."""
    T = jnp.asarray(state_space(Nbar, K).T)
    W0, dW = jnp.asarray(W0), jnp.asarray(dW)

    def W_fn(own, s):
        i = rank(jnp.asarray(s, jnp.int32), T, jnp)
        own = jnp.asarray(own, jnp.int32)
        return W0[i, own], dW[i, own]
    return W_fn


def decisions_from_table(sol, states):
    """The dl.Decisions of a `conventional.Solution` at states (B, K + 1), float64. W0, dW and Ve are NaN."""
    states = np.asarray(states, np.int64)
    sp = sol.space
    i = sp.index(states)
    ex = sol.exit[i]
    s_post = np.where(ex, 0, states)
    nan = np.full(ex.shape, np.nan)
    return dl.Decisions(V=jnp.asarray(sol.V[i]), x=jnp.asarray(np.nan_to_num(sol.x[i])), exit=jnp.asarray(ex),
                        W0=jnp.asarray(nan), dW=jnp.asarray(nan), s_post=jnp.asarray(s_post, jnp.int32),
                        Ve=jnp.full(len(states), jnp.nan, F64), entry=jnp.asarray(sol.entry[sp.index(s_post)]))


@partial(jax.jit, static_argnames=("scales",))
def _W_rows(params, own, s, scales):
    with jax.default_matmul_precision("highest"):
        return nn.continuation(params, scales)(own, s)


@partial(jax.jit, static_argnames=("par", "Nbar", "block"))
def _decisions_table(W0, dW, states, profit64, par, Nbar, block):
    """Decisions at every state, and the entry decision at every state read as a post-exit state."""
    W_fn = table_continuation(W0, dW, Nbar, par.K)

    def blk(st, k):
        return dl.decisions(W_fn, st, profit64, par, Nbar), dl.entry_at(W_fn, st, profit64, par, Nbar)
    return dl._blocked(blk, (states,), block, jax.random.PRNGKey(0))


def W_tables(W_fn, Nbar, par, block=65536):
    """W-hat^0 and Delta W-hat at every state vector of the table, float64 (S, K + 1), NaN where no firm."""
    sp = state_space(Nbar, par.K)
    W0, dW = sp.empty_table(), sp.empty_table()
    own, s = sp.row_level.astype(np.int32), sp.s[sp.row_state].astype(np.int32)
    has = hasattr(W_fn, "params")
    f = None if has else jax.jit(W_fn)
    for a in range(0, sp.R, block):
        o, ss = own[a:a + block], s[a:a + block]
        w0, dw = _W_rows(W_fn.params, o, ss, W_fn.scales) if has else f(o, ss)
        W0[sp.row_state[a:a + block], o] = np.asarray(w0, np.float64)
        dW[sp.row_state[a:a + block], o] = np.asarray(dw, np.float64)
    return W0, dW


def tables(W_fn, Nbar, par, max_evals=dl.MAX_EVALS):
    """The NN solution as a `conventional.Solution` on the table at cap Nbar: decisions at every state, with exact
    expectations whatever the training used, as in the research code of the paper. The NN's W values
    are cast to float64 before the closed forms. As in `conventional.Solution`, entry (S,) is lambda(s) at s read as a
    post-exit state (`dl.entry_at`), not the decision at the post-exit state of s. info holds W0, dW, the values of
    staying v_stay, V^e at s read as a post-exit state, and nonmonotone_exit, the number of states whose exit set is
    not a lower set of levels."""
    sp = state_space(Nbar, par.K)
    W0, dW = W_tables(W_fn, Nbar, par)
    profit64 = dl.profit_from_table(Nbar, par, F64)
    block = max(1, max_evals // (2 * 4 * 2 ** max(Nbar - 1, 0)))
    dec, (Ve, lam) = _decisions_table(jnp.asarray(W0), jnp.asarray(dW), jnp.asarray(sp.s, jnp.int32), profit64, par,
                                      Nbar, block)
    occ = sp.occupied
    V = np.where(occ, np.asarray(dec.V), np.nan)
    V[:, 0] = par.phi
    x = np.where(occ, np.asarray(dec.x), np.nan)
    ex = np.asarray(dec.exit) & occ
    prof = dl._profit_np(Nbar, par)
    xs, rho = C.gain_invest(np.nan_to_num(dW), par)
    v_stay = np.where(occ, prof - xs + par.beta * (np.nan_to_num(W0) + rho * np.nan_to_num(dW)), np.nan)
    nonmono = int((C.exit_cascade(np.where(occ, v_stay, np.inf), occ, par.phi) != ex).any(1).sum())
    return C.Solution(Nbar=Nbar, par=par, V=V, x=x, exit=ex, entry=np.asarray(lam),
                      info=dict(W0=W0, dW=dW, v_stay=v_stay, Ve=np.asarray(Ve), nonmonotone_exit=nonmono))


# ===================================================================================================== criterion B
def continuation64(params, scales):
    """nn.continuation with float64 outputs (accuracy runs in float64)."""
    W_fn = nn.continuation(params, scales)
    return lambda o, s: tuple(a.astype(F64) for a in W_fn(o, s))


class _Fixed:
    """A W_fn without parameters (a table continuation), passed to the jitted functions of dl as a static value."""
    def __init__(self, W_fn):
        self.W_fn = W_fn

    def __call__(self, params, scales):
        return lambda o, s: tuple(jnp.asarray(a, F64) for a in self.W_fn(o, s))


def _W64(W_fn):
    """(params, continuation, scales) that rebuild W_fn in float64 inside the jitted functions of dl."""
    if hasattr(W_fn, "params"):
        return W_fn.params, continuation64, W_fn.scales
    return None, _Fixed(W_fn), None


def criterion_B(W_fn, own, s, weight, profit_fn, par, Nbar, *, enum_max=16384, draws=1024, key=None,
                max_evals=dl.MAX_EVALS):
    """The Bellman residual eta = |B V-hat - V-hat| at state vectors (own (B,), s (B, K + 1)) with weights (B,)
    (criterion (ii) of the paper). B V-hat is the right side of equation (bellman): the rivals follow the
    NN's exit and investment at s, the entrant the NN's entry decision at the package post-exit state, the firm's
    own investment and exit are maximized, and V-hat at the successors comes from `dl.vhat_fn(W_fn)` in float64.
    Expectations are enumerated when 2^(Nbar - 1) < enum_max (so Nbar = 15 samples by default); otherwise two
    replicas of `draws` stratified draws are used, as the paper's estimator does: their W(0)
    and W(1) are averaged, B V-hat is computed from the average, and the noise is 0.5 |B_1 V-hat - B_2 V-hat|.
    enum_max = 0 forces sampling. `dl.bellman_rows` computes B V-hat. Returns H(B V-hat, V-hat; weights) in percent,
    p99 and p99.9 of eta / max(|V-hat|, f), the max over the given states, the noise and the per-row arrays."""
    params, cont, scales = _W64(W_fn)
    key = jax.random.PRNGKey(0) if key is None else key
    exact = enum_max > 0 and 2 ** max(Nbar - 1, 0) < enum_max
    sfn = E.Exact() if exact else E.Sampled(int(draws))
    setup = dl.Setup(par, Nbar, scales, cont, sfn, max_evals)
    s = np.asarray(s, np.int32)
    own = np.asarray(own, np.int32)
    weight = np.asarray(weight, float)
    states, inv = np.unique(s, axis=0, return_inverse=True)
    r = dl.bellman_rows(params, states, own, inv.ravel().astype(np.int32), key, profit_fn, setup,
                        replicas=1 if exact else 2)
    B, V, noise = r["BV"], r["V"], r["noise"]
    eta = np.abs(B - V)
    m = weight > 0
    f = 0.01 * float((weight[m] * np.abs(V[m])).sum() / weight[m].sum())
    e = eta / np.maximum(np.abs(V), f)
    return dict(H=float(100 * (weight * eta).sum() / (weight * np.abs(V)).sum()),
                p99=wquantile(e[m], weight[m], 0.99), p999=wquantile(e[m], weight[m], 0.999), max=float(e[m].max()),
                noise_H=float(100 * (weight * noise).sum() / (weight * np.abs(V)).sum()), noise_max=float(noise.max()),
                exact=exact, floor=f, eta=eta, V=V, BV=B)


def criterion_B_table(sol_nn, W_fn, mu, all_states=True, max_evals=dl.MAX_EVALS):
    """criterion_B at the state vectors with mu > 0, exact expectations, float64 profits. With all_states it also gives
    the largest residual over every state vector of the table (the paper's appendix on the largest errors), relative to
    max(|V-hat|, f) with the floor f of mu."""
    sp, par, Nbar = sol_nn.space, sol_nn.par, sol_nn.Nbar
    prof = dl.profit_from_table(Nbar, par, F64)
    own, st = sp.row_level, sp.row_state
    w = mu[st, own]
    sel = w > 0
    r = criterion_B(W_fn, own[sel], sp.s[st[sel]], w[sel], prof, par, Nbar, max_evals=max_evals)
    out = {k: v for k, v in r.items() if k not in ("eta", "V", "BV")}
    if all_states:
        ra = criterion_B(W_fn, own, sp.s[st], np.ones(len(own)), prof, par, Nbar, max_evals=max_evals)
        out["max_all"] = float(np.max(ra["eta"] / np.maximum(np.abs(ra["V"]), r["floor"])))
        out["max_all_abs"] = float(ra["eta"].max())
    return out


# ===================================================================================================== criterion C
@partial(jax.jit, static_argnames=("par", "Nbar"))
def _succ_rows(own, s, x, ex, lam, par, Nbar):
    own_n, s_n, w = C.successors(own, s, x, ex, lam, par, Nbar)
    T = jnp.asarray(state_space(Nbar, par.K).T)
    return (rank(s_n, T, jnp) * (par.K + 1) + own_n).astype(jnp.int32), w


def successor_data(sol, chunk=16384):
    """Successor indices (R, L, 2) into the flattened table and weights (R, L) of every state vector when the own
    firm stays and the rivals and the entrant follow the table's policies, with entry at the post-exit state that
    includes the own firm (own_incl = 1), as in the research code of the paper. Computed once, in chunks of rows, and
    kept as a list of (idx, w) chunks on the device (at Nbar = 6 about 1.7 GB in all)."""
    sp, par, Nbar = sol.space, sol.par, sol.Nbar
    own = sp.row_level
    s = sp.s[sp.row_state].astype(np.int64)
    ex = sol.exit[sp.row_state]
    _, j_tilde = C.post_exit_rows(s, own, ex, sp.T)
    lam = sol.entry[j_tilde].astype(float)
    x = np.nan_to_num(sol.x[sp.row_state])
    idx, w = [], []
    for a in range(0, sp.R, chunk):
        b = slice(a, a + chunk)
        i_, w_ = _succ_rows(jnp.asarray(own[b], jnp.int32), jnp.asarray(s[b], jnp.int32), jnp.asarray(x[b]),
                            jnp.asarray(ex[b]), jnp.asarray(lam[b]), par, Nbar)
        idx.append(i_)
        w.append(w_)
    return list(zip(idx, w))


@jax.jit
def _expect_rows(Vflat, idx, w):
    return jnp.einsum("rl,rln->rn", w, Vflat[idx])


def _iterate_values(sol, V0, update, tol, maxit, succ):
    sp = sol.space
    V = np.where(sp.occupied, V0, 0.0)
    V[:, 0] = sol.par.phi
    for it in range(maxit):
        Vj = jnp.asarray(V.ravel())
        W = np.concatenate([np.asarray(_expect_rows(Vj, i_, w_)) for i_, w_ in succ])
        new = update(W)
        Vn = V.copy()
        Vn[sp.row_state, sp.row_level] = new
        d = float(np.max(np.abs(Vn - V)))
        V = Vn
        if d < tol:
            break
    return np.where(sp.occupied | (np.arange(V.shape[1]) == 0), V, np.nan), it + 1


def policy_value(sol_nn, tol=1e-10, maxit=2000, succ=None):
    """V^pi-hat (float64): the value of following the NN's own investment and exit with rivals and the entrant at
    the NN tables, by iterating the Bellman equation of these decisions from V-hat to a sup change of tol (a
    tolerance for table policy evaluation, not for NN iterations)."""
    sp, par = sol_nn.space, sol_nn.par
    succ = succ or successor_data(sol_nn)
    prof = dl._profit_np(sol_nn.Nbar, par)[sp.row_state, sp.row_level]
    x = np.nan_to_num(sol_nn.x[sp.row_state, sp.row_level])
    rho = C.rho_of(x, par)
    ex = sol_nn.exit[sp.row_state, sp.row_level]
    upd = lambda W: np.where(ex, par.phi, prof - x + par.beta * (W[:, 0] + rho * (W[:, 1] - W[:, 0])))   # noqa
    V, n = _iterate_values(sol_nn, sol_nn.V, upd, tol, maxit, succ)
    return V


def best_response(sol_nn, V0, tol=1e-10, maxit=2000, succ=None):
    """V^BR (float64): the value of a best response of one firm to rivals and an entrant at the NN tables, by value
    iteration with the firm's own investment and exit maximized, from V0 (V^pi-hat) to a sup change of tol."""
    sp, par = sol_nn.space, sol_nn.par
    succ = succ or successor_data(sol_nn)
    prof = dl._profit_np(sol_nn.Nbar, par)[sp.row_state, sp.row_level]

    def upd(W):
        v, _ = C.stay_value(prof, W[:, 1], W[:, 0], par)
        return np.maximum(v, par.phi)
    V, n = _iterate_values(sol_nn, V0, upd, tol, maxit, succ)
    return V


def criterion_C(sol_nn, mu, tol=1e-10):
    """The exploitability e = V^BR - V^pi-hat (criterion (iii) of the paper). mu: one distribution or a
    dict {name: distribution}. Returns, per distribution, H(V^BR, V^pi-hat; mu) in percent, p99 and p99.9 of
    e / max(V^pi-hat, f), and the largest gain over all state vectors (absolute)."""
    succ = successor_data(sol_nn)
    Vp = policy_value(sol_nn, tol, succ=succ)
    Vb = best_response(sol_nn, Vp, tol, succ=succ)
    occ = sol_nn.space.occupied
    e = np.where(occ, Vb - Vp, 0.0)
    out = dict(max_abs=float(e.max()), min_abs=float(e.min()))
    for name, m in (mu.items() if isinstance(mu, dict) else [("mu", mu)]):
        m = np.where(occ, m, 0.0)
        t = tails(np.where(occ, Vb, 0.0), np.where(occ, Vp, 0.0), m)
        out[name] = dict(H=H(np.where(occ, Vb, 0.0), np.where(occ, Vp, 0.0), m), p99=t["p99"], p999=t["p999"],
                         max_visited=t["max_visited"])
    out["V_pi"], out["V_BR"] = Vp, Vb
    return out


# ===================================================================================================== shares
def shares(sol_nn, sol_exact, T=10000, paths=10, burn=1000, seed=0):
    """The largest absolute difference, in percentage points, of the shares of periods with n firms between the NN
    tables and the exact solution, simulated with the same coupled random numbers."""
    a = simulate.summarize(simulate.simulate(sol_nn, T=T, paths=paths, seed=seed, burn=burn, coupled=True))
    b = simulate.summarize(simulate.simulate(sol_exact, T=T, paths=paths, seed=seed, burn=burn, coupled=True))
    gaps = {n: abs(a["firms_pct"].get(n, {"mean": 0.0})["mean"] - b["firms_pct"][n]["mean"]) for n in b["firms_pct"]}
    return dict(max_gap=float(max(gaps.values())), gaps=gaps,
                nn={n: v["mean"] for n, v in a["firms_pct"].items()}, exact={n: v["mean"] for n, v in b["firms_pct"].items()})


# ===================================================================================================== checks and report
def check(result, Nbar, verbose=True):
    """Compare a run's criteria with the worst-seed bounds of THRESHOLDS (statistical checks: PASS or FAIL, raising
    only under DEEPIO_STRICT=1). result holds "A" (criterion_A), optionally "B", "C" and "shares"."""
    th = THRESHOLDS[Nbar]
    ok = [checks.report(f"H(V-hat, V*; mu*), Nbar = {Nbar}, percent", result["A"]["H_V_star"], th["H_A"],
                        kind="statistical", verbose=verbose),
          checks.report("E|x-hat - x*| under mu*", result["A"]["Ex_gap"], th["Ex"], kind="statistical", verbose=verbose),
          checks.report("decision mismatches beyond the margin on the visited set", result["A"]["mis_beyond"], 0,
                        kind="statistical", verbose=verbose)]
    if "p99_A" in th:
        ok.append(checks.report("p99 of e_rel of V-hat under mu*, percent", 100 * result["A"]["V_p99"], th["p99_A"],
                                kind="statistical", verbose=verbose))
    if "B" in result:
        ok.append(checks.report("H(B V-hat, V-hat), percent", result["B"]["H"], th["H_B"], kind="statistical",
                                verbose=verbose))
    if "C" in result:
        ok.append(checks.report("H(V^BR, V^pi-hat), percent", result["C"]["H"], th["H_C"], kind="statistical",
                                verbose=verbose))
    if "shares" in result:
        ok.append(checks.report("largest gap of the firm-count shares, points", result["shares"]["max_gap"],
                                th["shares"], kind="statistical", verbose=verbose))
    return all(ok)


def report(rows):
    """A plain-text table of runs: one dict per run with keys label, H_A, p99, Ex, mis, H_B, H_C, shares, status,
    iterations, seconds (missing keys print as '-')."""
    cols = [("label", "{}"), ("status", "{}"), ("iterations", "{}"), ("seconds", "{:.0f}"), ("H_A", "{:.4f}"),
            ("p99", "{:.3f}"), ("Ex", "{:.2e}"), ("mis", "{}"), ("H_B", "{:.4f}"), ("H_C", "{:.2e}"),
            ("shares", "{:.2f}")]
    lines = ["  ".join(f"{c:>10}" for c, _ in cols)]
    for r in rows:
        lines.append("  ".join(f"{(fmt.format(r[c]) if r.get(c) is not None else '-'):>10}" for c, fmt in cols))
    return "\n".join(lines)
