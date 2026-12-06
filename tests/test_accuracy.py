"""Criteria A, B and C at the shipped exact MPE, sampled against exact criterion B, an NN fitted to the exact
continuation values (slow) and the method at Nbar = 4 and 6 (on a GPU)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from deepio import accuracy as A, checks, conventional as C, dl, nn

F64 = jnp.float64


def iteration_W(sol, tab):
    """One iteration from a table: (V', W-hat tables W0 and Delta W (S, K + 1) of the iteration's info["W"])."""
    sp = sol.space
    V1, x1, chi1, lam1, info = C.iteration_numpy(sol.V, sol.x, sol.exit, tab)
    W0, dW = sp.empty_table(), sp.empty_table()
    W0[sp.row_state, sp.row_level] = info["W"][:, 0]
    dW[sp.row_state, sp.row_level] = info["W"][:, 1] - info["W"][:, 0]
    return (V1, x1, chi1, lam1), W0, dW


def test_criteria_at_the_mpe(par, table4, exact4, mu4):
    """At the shipped Nbar = 4 MPE, A = 0; B of the continuation values of one iteration equals that iteration's own
    change r (the iteration after it; within 1e-12, about 9e-9 in all); C <= 2 r_max / (1 - beta) absolute (the research
    value is 4e-12 to 2.3e-11 in the research code of the paper); and C > 0 when one rival level's investment
    is raised by 1e-3."""
    sp, occ = exact4.space, exact4.space.occupied
    rA = A.criterion_A(exact4, exact4, mu4)
    assert rA["H_V_star"] == 0 and rA["Ex_gap"] == 0 and rA["exit_mis_share"] == 0 and rA["entry_mis_share"] == 0
    (V1, x1, chi1, lam1), W0, dW = iteration_W(exact4, table4)
    V2 = C.iteration_numpy(V1, x1, chi1, table4)[0]
    r = np.abs(V2 - V1)
    H_r = A.H(np.where(occ, V2, 0.0), np.where(occ, V1, 0.0), mu4)
    rB = A.criterion_B_table(exact4, A.table_continuation(W0, dW, 4, par.K), mu4)
    assert rB["exact"]
    checks.report("|H_B - H(r)|, percent", abs(rB["H"] - H_r), 1e-12)
    checks.report("|max_all_abs of B - max r|", abs(rB["max_all_abs"] - np.max(r[occ])), 1e-12)
    print(f"B = {rB['H']:.4e} percent of E_mu V (r: {H_r:.4e}); max |B V - V| = {rB['max_all_abs']:.3e}")
    rC = A.criterion_C(exact4, mu4)
    bound = 2 * np.max(r[occ]) / (1 - par.beta)
    checks.report("criterion C at the MPE, max over state vectors (absolute)", rC["max_abs"], bound)
    print(f"C = {rC['mu']['H']:.3e} percent of E_mu V^pi")
    pert = C.Solution(4, par, exact4.V, exact4.x.copy(), exact4.exit, exact4.entry)
    lev = 6
    pert.x[:, lev] = np.where(occ[:, lev] & ~exact4.exit[:, lev], pert.x[:, lev] + 1e-3, pert.x[:, lev])
    rCp = A.criterion_C(pert, mu4)
    print(f"C with x on level {lev} raised by 1e-3: max {rCp['max_abs']:.3e}, H {rCp['mu']['H']:.3e} percent")
    assert rCp["max_abs"] > 100 * max(rC["max_abs"], 1e-12)


@pytest.mark.slow
def test_sampled_criterion_B(par, table4, exact4, mu4):
    """Criterion B with 1,024 stratified draws (enum_max = 0) against the exact one on the visited set at
    Nbar = 4, at continuation values perturbed by up to 1e-3 relative: the H differ by at most 3 times the reported
    noise plus 2 percent of the exact H."""
    sp = exact4.space
    _, W0, dW = iteration_W(exact4, table4)
    rng = np.random.default_rng(0)
    W0p = W0 * (1 + 1e-3 * rng.uniform(-1, 1, W0.shape))
    dWp = dW * (1 + 1e-3 * rng.uniform(-1, 1, dW.shape))
    W_fn = A.table_continuation(W0p, dWp, 4, par.K)
    vis = A.visited_set(mu4)
    st, own = np.nonzero(vis)
    prof = dl.profit_from_table(4, par, F64)
    ex = A.criterion_B(W_fn, own, sp.s[st], mu4[st, own], prof, par, 4)
    sm = A.criterion_B(W_fn, own, sp.s[st], mu4[st, own], prof, par, 4, enum_max=0, draws=1024,
                       key=jax.random.PRNGKey(3))
    assert ex["exact"] and not sm["exact"]
    print(f"H_B exact {ex['H']:.5f}, sampled {sm['H']:.5f} percent, noise {sm['noise_H']:.2e}")
    checks.report("|H_B sampled - H_B exact| - 3 noise - 0.02 H_B exact", abs(sm["H"] - ex["H"]) -
                  3 * sm["noise_H"] - 0.02 * ex["H"], 0.0)


def fit_to_exact(par, table4, exact4, width=128, steps=20000, seed=0):
    """An NN fitted to the exact W(0), Delta W of the shipped Nbar = 4 MPE (one iteration from it) on every state
    vector, with the staircase 1e-3 to 1e-5 in 8 chunks. Returns (params, scales, seconds, loss)."""
    import time
    sp = exact4.space
    _, W0, dW = iteration_W(exact4, table4)
    sc = dl.scales_from_table(4, par)
    cfg = dl.Config(Nbar=4, width=width, inner=8, lr_peak=1e-3, steps=steps, seed=seed)
    st = dl.init_state(cfg)
    states = jnp.asarray(sp.s, jnp.int32)
    own, state = jnp.asarray(sp.row_level, jnp.int32), jnp.asarray(sp.row_state, jnp.int32)
    W0t = jnp.asarray(W0[sp.row_state, sp.row_level], jnp.float32)
    W1t = W0t + jnp.asarray(dW[sp.row_state, sp.row_level], jnp.float32)
    batch = dl.make_batch(states, own, state, W0t, W1t, sc, sp.R)
    t = time.perf_counter()
    params, _, loss = dl.fit(st.params, st.opt_state, batch, cfg.lr_peak, cfg, jax.random.PRNGKey(seed + 1))
    jax.block_until_ready(params)
    return params, sc, time.perf_counter() - t, loss


@pytest.mark.slow
def test_fit_to_exact_values(par, table4, exact4, mu4):
    """An NN fitted to the exact continuation values reproduces every exit and entry decision whose exact
    margin exceeds 0.045 percent of E_mu* V* on the visited set; H_A and the all-state mismatch counts are printed."""
    params, sc, secs, loss = fit_to_exact(par, table4, exact4)
    sol = A.tables(nn.continuation(params, sc), 4, par)
    rA = A.criterion_A(sol, exact4, mu4)
    occ = exact4.space.occupied
    print(f"fit {secs:.0f} s, loss {loss:.2e}; H_A {rA['H_V_star']:.4f} percent; exit mismatches on all states "
          f"{int(((sol.exit != exact4.exit) & occ).sum())}, entry {int((sol.entry != exact4.entry).sum())}; on the "
          f"visited set {rA['exit_mis_visited']} and {rA['entry_mis_visited']}, beyond the margin {rA['mis_beyond']}")
    assert rA["mis_beyond"] == 0


@pytest.mark.gpu
@pytest.mark.slow
def test_method_nbar4(par, exact4, mu4):
    """Notebook 02's design (`dl.profit_table_design(4, every_state=True)`, seed 0): H_A <= 0.041 percent, no
    decision mismatch beyond the margin on the visited set, the plateau stop. About 8 min on an L4."""
    cfg = dl.profit_table_design(4, every_state=True)
    res = dl.solve(cfg, verbose=10)
    sol = A.tables(nn.continuation(res.params, dl.scales_from_table(4, par)), 4, par)
    rA = A.criterion_A(sol, exact4, mu4)
    print(f"{res.status} after {res.st.it} iterations, {res.timing['run_s']:.0f} s; H_A {rA['H_V_star']:.4f}")
    assert res.status == "plateau"
    checks.report("H(V-hat, V*; mu*), percent", rA["H_V_star"], A.THRESHOLDS[4]["H_A"])
    assert rA["mis_beyond"] == 0


@pytest.mark.gpu
@pytest.mark.slow
def test_method_nbar6(par):
    """Notebook 03's design (`dl.profit_table_design(6)`, seed 0): H_A on mu* <= 0.2 percent (the top of the paper's
    range with sampled training states) and the firm-count shares within 0.7 points of the exact ones. About 25 min on
    an L4."""
    from deepio import data
    exact6 = data.load_solution(6)
    mu6 = A.firm_periods(exact6)
    res = dl.solve(dl.profit_table_design(6), verbose=10)
    sol = A.tables(nn.continuation(res.params, dl.scales_from_table(6, par)), 6, par)
    rA = A.criterion_A(sol, exact6, mu6)
    sh = A.shares(sol, exact6)
    print(f"{res.status} after {res.st.it} iterations, {res.timing['run_s']:.0f} s; H_A {rA['H_V_star']:.4f}; "
          f"shares {sh['max_gap']:.2f}")
    assert res.status == "plateau"
    checks.report("H(V-hat, V*; mu*), percent", rA["H_V_star"], 0.2)
    checks.report("largest gap of the firm-count shares, points", sh["max_gap"], 0.7)
