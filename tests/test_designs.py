"""Benchmark cases with known solutions for the designs of notebooks 02-04: the JAX price game, the value bound,
training states without a table, the training residual, the stops and the decay, the simulation of NN industries,
criterion B without a table, the presets, the inline copies of the notebooks, the paper's runtimes, QUICK mode in the
checks and more firms than quality levels."""
import ast
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from deepio import accuracy as A, checks, conventional as C, data, dl, params as P, static_game as G
from deepio import training_states as TS
from deepio.states import state_space

F64 = jnp.float64
ROOT = Path(__file__).resolve().parent.parent


def mpe_continuation(exact, tab):
    """W_fn of the continuation values of one iteration from the shipped MPE (float64 tables)."""
    sp = exact.space
    *_, info = C.iteration_numpy(exact.V, exact.x, exact.exit, tab)
    W0, dW = sp.empty_table(), sp.empty_table()
    W0[sp.row_state, sp.row_level] = info["W"][:, 0]
    dW[sp.row_state, sp.row_level] = info["W"][:, 1] - info["W"][:, 0]
    return A.table_continuation(W0, dW, exact.Nbar, exact.par.K)


def table_setup(W_fn, Nbar, par, successors_fn):
    """A dl.Setup whose continuation is the fixed W_fn (no parameters)."""
    sc = dl.scales_from_table(Nbar, par)
    return dl.Setup(par, Nbar, sc, lambda p, s: W_fn, successors_fn)


# ===================================================================================================== price game
@pytest.mark.parametrize("Nbar", [3, 4, 5, 6])
def test_price_game_jax_equals_numpy(par, Nbar):
    """`static_game.profit_jax` equals `static_game.profit_table` at every state vector (float64: within 1e-10
    relative; float32: within 1e-5)."""
    sp = state_space(Nbar, par.K)
    ref = dl._profit_np(Nbar, par)[sp.row_state, sp.row_level]
    own, s = jnp.asarray(sp.row_level, jnp.int32), jnp.asarray(sp.s[sp.row_state], jnp.int32)
    for dt, tol in ((F64, 1e-10), (jnp.float32, 1e-5)):
        pi = np.asarray(jax.jit(lambda o, s: G.profit_jax(o, s, Nbar, par, dt))(own, s), float)
        checks.report(f"JAX price game vs profit_table, Nbar = {Nbar}, {jnp.dtype(dt).name}, relative",
                      float(np.max(np.abs(pi - ref) / ref)), tol)


def test_price_game_jax_at_m20(par):
    """At 200 random states with M = 20, Nbar = 15, the float32 JAX game equals `nash_markups` within 1e-5
    relative at every occupied level."""
    p20 = P.params(M=20.0)
    s = TS.explore(np.random.default_rng(0), 200, 15, p20.K)
    m, sig = G.nash_markups(s, 15, p20)
    ref = p20.M * sig * m
    own = np.repeat(np.arange(p20.K + 1)[None, :], len(s), 0)
    pi = np.asarray(G.GameProfit(15, p20)(own, np.repeat(s[:, None, :], p20.K + 1, 1)), float)
    occ = s > 0
    occ[:, 0] = False
    checks.report("JAX price game vs nash_markups, M = 20, Nbar = 15, float32, relative",
                  float(np.max(np.abs(pi - ref)[occ] / ref[occ])), 1e-5)


def test_value_bound(par):
    """With a table the largest profit is the monopolist's on level K with Nbar - 1 phantom products, so the
    two value bounds agree (relative 1e-12); at M = 20, Nbar = 15 the monopolist earns 101.39624 and the design
    without a table has c0 = 80, Nscale = 2.5 and Vmax = 1,351.95."""
    for Nbar in (3, 4, 5):
        a = dl.scales_from_table(Nbar, par).Vmax
        b = G.monopoly_profit(Nbar, par) / (1 - par.beta)
        assert abs(a - b) <= 1e-12 * b
    p20 = P.params(M=20.0)
    assert abs(G.monopoly_profit(15, p20) - 101.39624) < 1e-5
    sc = dl.scales_from_game(15, p20)
    assert sc.c0 == 80.0 and sc.nscale == 2.5 and abs(sc.Vmax - 1351.95) < 0.01
    st = dl.scales_from_table(4, P.params(M=10.0))
    assert st.c0 == 20.0 and st.nscale == 1.0                     # with a table at every M (fidelity N6)


# ===================================================================================================== states
def test_states_without_a_table(par, monkeypatch):
    """The QUICK design without a table at M = 20, Nbar = 15 runs 3 iterations without ever building the
    state space (monkeypatched to raise); its industries and new states are valid (counts >= 0, column 0 zero, at
    most Nbar firms, at least one); the shares are a half, a quarter and a quarter; `perturb` keeps the levels in
    1..K and at most Nbar firms."""
    def boom(*a, **k):
        raise AssertionError("state_space called without a table")
    import deepio.states
    for mod in (deepio.states, dl, TS, A):
        monkeypatch.setattr(mod, "state_space", boom)
    cfg = dl.quick(dl.price_game_design(15, M=20))
    res = dl.solve(cfg)
    assert len(res.history) == 3 and all(np.isfinite(r["loss_last"]) for r in res.history)
    K = cfg.par.K

    def valid(H):
        n = H[:, 1:].sum(1)
        return H.min() >= 0 and np.all(H[:, 0] == 0) and n.max() <= 15 and n.min() >= 1
    assert valid(res.chains)
    cs = cfg.states
    assert TS._shares(cs) == (256, 128, 128)
    new_states = TS.game_states(cs, 15, cfg.par)
    run = dl.build(cfg)
    sim = lambda s, k: dl.step_at(res.params, s, k, run.profit_fn, run.setup)      # noqa: E731
    _, new = new_states(res.chains, sim, jax.random.PRNGKey(1), np.random.default_rng(1))
    assert new.shape == (cs.n_new, K + 1) and valid(new)
    pert = TS.perturb(np.random.default_rng(2), res.chains, 2000, 15, K)
    assert valid(pert) and pert[:, 1:].sum(1).max() <= 15


def test_more_firms_than_levels(par):
    """With Nbar above the number of levels K (Nbar = 55 > K = 19 at M = 100), a state has at most K occupied
    levels, so `dl.rows_of` gives min(Nbar, K) rows per state, the same rows as at Nbar = K, and the design without a
    table runs (a QUICK-size solve at Nbar = 21 > K, two iterations)."""
    K = par.K
    rng = np.random.default_rng(0)
    H = TS.explore(rng, 64, 21, K, frac_uniform=0.0)
    H[0, 1:] = 1                                                  # every level occupied: 19 rows
    own, state, valid = dl.rows_of(H, 21)
    assert own.shape == state.shape == valid.shape == (64 * K,)
    for a, b in zip((own, state, valid), dl.rows_of(H, K)):
        assert np.array_equal(a, b)
    assert np.array_equal(np.bincount(state[valid], minlength=64), (H[:, 1:] > 0).sum(1))
    cfg = dl.quick(dl.price_game_design(21, M=30))
    cfg = replace(cfg, width=8, steps=8, max_iter=2, states=replace(cfg.states, n_new=128, fitted=256, buffer=512,
                                                                    n_chains=16, burn=2),
                  probe=replace(cfg.probe, chains=8, near=4, draws=4))
    res = dl.solve(cfg)
    assert len(res.history) == 2 and all(np.isfinite(r["loss_last"]) and np.isfinite(r["res"]) for r in res.history)


# ===================================================================================================== residual
def test_residual_at_the_mpe(par, table4, exact4):
    """At the continuation values of one iteration from the shipped Nbar = 4 MPE, `dl.residual` with exact
    expectations is at most 1e-9 relative to max |V| at every occupied level of every state vector; with 64 draws the
    targets are unbiased: over 32 keys the mean of the row-averaged W(0) and W(1) is within 3 standard errors of the
    exact one."""
    W_fn = mpe_continuation(exact4, table4)
    sp = state_space(4, par.K)
    prof = dl.profit_from_table(4, par, F64)
    r = dl.residual(None, sp.s, jax.random.PRNGKey(0), prof, table_setup(W_fn, 4, par, dl.E.Exact()))
    rel = float(r["eta"].max() / np.abs(r["V"]).max())
    checks.report("Bellman residual at the MPE, exact expectations, relative", rel, 1e-9)
    assert len(r["eta"]) == int(sp.occupied[:, 1:].sum())
    rows = np.random.default_rng(0).choice(sp.S, 512, replace=False)
    states = sp.s[rows].astype(np.int32)
    own, state, valid = dl.rows_of(states, 4)
    own, state = own[valid], state[valid]
    ex = dl.bellman_rows(None, states, own, state, jax.random.PRNGKey(1), prof, table_setup(W_fn, 4, par,
                                                                                            dl.E.Exact()))
    smp = table_setup(W_fn, 4, par, dl.E.Sampled(64))           # one setup, so one compilation for the 32 keys
    D = np.array([[(b["W0"] - ex["W0"]).mean(), (b["W1"] - ex["W1"]).mean()]
                  for b in (dl.bellman_rows(None, states, own, state, jax.random.PRNGKey(100 + k), prof, smp)
                            for k in range(32))])
    z = D.mean(0) / (D.std(0, ddof=1) / np.sqrt(len(D)))
    print(f"z-scores of the sampled targets {z}")
    assert np.all(np.abs(z) < 3.0), z


# ===================================================================================================== stops
def test_floor_plateau():
    """The stop of the design without a table: on a flat sequence of frozen probes it stops at the 5th (the
    reference plus 4); a fall of 1 percent per probe (3.9 percent over 4 probes) also stops there; a fall of 2 percent
    per probe (7.8 percent over 4) never stops; one 10 percent fall resets the reference and stops 4 probes later."""
    cfg = dl.price_game_design(15, M=20)

    def run(seq):
        ref, recent = None, []
        for j, v in enumerate(seq):
            ref, recent, stop = dl.floor_plateau(v, ref, recent, cfg)
            if stop:
                return j + 1
        return None
    assert run([1.0] * 20) == 5
    assert run([0.99 ** j for j in range(50)]) == 5
    assert run([0.98 ** j for j in range(50)]) is None
    assert run([1.0] + [0.9] * 20) == 9


def test_decay_schedule():
    """The design without a table runs at 3e-3 through iteration 60 (61 iterations), then x 0.93 per iteration;
    the rate reaches the floor 1e-5 at iteration 139, the first frozen probe is at 140 and a flat residual stops the
    run after 161 iterations; one guard event at iteration 48 (the paper's timing run) halves the rate, the floor
    comes at 130 and the run stops after 151; after a guard event at the floor the halved rate stays."""
    cfg = dl.price_game_design(15, M=20)
    rates, n = dl.schedule_replay(cfg)
    assert n == 161 and all(r == 3e-3 for r in rates[:61]) and np.isclose(rates[61], 3e-3 * 0.93)
    assert rates[138] > 1e-5 and rates[139] == 1e-5
    rates, n = dl.schedule_replay(cfg, guard_at=(48,))
    assert n == 151 and rates[49] == 1.5e-3 and rates[129] > 1e-5 and rates[130] == 1e-5
    rates, n = dl.schedule_replay(cfg, guard_at=(150,))      # a guard event at the floor: the halved rate stays
    assert rates[150] == 1e-5 and all(r == 5e-6 for r in rates[151:])


# ===================================================================================================== simulation
def test_simulate_the_mpe(par, table4, exact4):
    """`training_states.simulate` with the shipped Nbar = 4 MPE (continuation values of one iteration, exact
    expectations): the shares of periods with 3 and 4 firms over 512 industries x 1,000 periods after 100 agree
    with data/moments.json (10 paths of 10,000 periods) within 4 combined standard errors."""
    W_fn = mpe_continuation(exact4, table4)
    setup = table_setup(W_fn, 4, par, dl.E.Exact())
    s0 = TS.start(512, par)
    out = TS.simulate(None, s0, 1000, jax.random.PRNGKey(0), dl.profit_from_table(4, par, F64), setup, burn=100)
    ref = data.load_moments()["exact_M5"]["4"]["firms_pct"]
    for n in (3, 4):
        per = 100 * (out["firms"] == n).mean(0)                    # each industry's share, independent industries
        se = per.std(ddof=1) / np.sqrt(len(per))
        r = ref[str(n)]
        se_ref = (r["max"] - r["min"]) / 4 / np.sqrt(10)        # range / 4 as the sd of a path
        z = (per.mean() - r["mean"]) / np.hypot(se, se_ref)
        print(f"{n} firms {per.mean():.2f} percent (se {se:.2f}) against {r['mean']:.2f} (se {se_ref:.2f})")
        assert abs(z) < 4.0
    assert out["states"].shape == (1000, 512, par.K + 1) and out["last"].shape == (512, par.K + 1)


# ===================================================================================================== criterion B
def test_criterion_B_without_a_table(par, table4, exact4, mu4):
    """At M = 5, Nbar = 4, criterion B with the JAX price game equals criterion B with the table of profits under the
    same keys on the 500 heaviest visited rows (1e-6 relative); at the MPE the sampled H_B (1,024 draws, 2,000 heaviest
    visited rows) meets the rule of the test of criterion B in test_accuracy.py against the exact one: |H_s - H_e| <= 3
    noise_H + 0.02 H_e (sampled about 0.007 percent, exact about 1e-8)."""
    W_fn = mpe_continuation(exact4, table4)
    sp = exact4.space
    st, own = np.nonzero(A.visited_set(mu4))
    top = np.argsort(-mu4[st, own])[:2000]
    st, own = st[top], own[top]
    w, s = mu4[st, own], sp.s[st]
    key = jax.random.PRNGKey(7)
    h = slice(0, 500)
    tab = A.criterion_B(W_fn, own[h], s[h], w[h], dl.profit_from_table(4, par, F64), par, 4, enum_max=0, draws=256,
                        key=key)
    game = A.criterion_B(W_fn, own[h], s[h], w[h], G.GameProfit(4, par, F64), par, 4, enum_max=0, draws=256, key=key)
    assert abs(tab["H"] - game["H"]) <= 1e-6 * tab["H"] and np.allclose(tab["eta"], game["eta"], rtol=1e-6,
                                                                        atol=1e-12)
    ex = A.criterion_B(W_fn, own, s, w, G.GameProfit(4, par, F64), par, 4)
    sm = A.criterion_B(W_fn, own, s, w, G.GameProfit(4, par, F64), par, 4, enum_max=0, draws=1024, key=key)
    assert ex["exact"] and not sm["exact"]
    print(f"H_B exact {ex['H']:.2e}, sampled {sm['H']:.5f} percent, noise {sm['noise_H']:.5f}")
    checks.report("|H_B sampled - H_B exact| - 3 noise - 0.02 H_B exact", abs(sm["H"] - ex["H"]) -
                  3 * sm["noise_H"] - 0.02 * ex["H"], 0.0)


# ===================================================================================================== presets
def test_presets():
    """The presets reproduce the paper's settings (its table of settings and the paragraph "Designs with a table of
    profits"), and `dl.quick` keeps the structure of each design at the CI size."""
    a = dl.profit_table_design(4, every_state=True)
    b = dl.profit_table_design(6)
    c = dl.price_game_design(15, M=20)
    common = dict(width=256, depth=3, batch=1024, lr_floor=1e-5)
    for cfg in (a, b, c):
        assert all(getattr(cfg, k) == v for k, v in common.items())
    for cfg in (a, b):
        assert (cfg.table, cfg.steps, cfg.inner, cfg.schedule, cfg.lr_peak, cfg.window, cfg.drop, cfg.cut) == \
            (True, 6000, 8, "staircase", 1e-3, 8, 0.1, 0.3)
        assert (cfg.min_iter, cfg.max_iter, cfg.polish, cfg.polish_lr, cfg.unfreeze, cfg.guard) == \
            (30, 200, 10, 1e-4, 1, 0.0)
        assert (cfg.probe.kind, cfg.probe.uniform, cfg.probe.chains, cfg.probe.every) == ("max", 4096, 1024, 1)
        assert (cfg.states.n_chains, cfg.states.adv, cfg.states.adv_after, cfg.states.burn) == (1024, 4, 4, 20)
        assert cfg.par.M == 5.0
    assert a.every_state and not b.every_state and b.draws == 64
    assert (b.states.n_new, b.states.fitted, b.states.buffer, b.states.random) == (8192, 16384, 65536, "explore")
    assert (c.table, c.every_state, c.draws, c.steps, c.inner, c.schedule, c.lr_peak, c.decay_at, c.decay) == \
        (False, False, 64, 3000, 1, "decay", 3e-3, 60, 0.93)
    assert (c.window, c.drop, c.min_iter, c.max_iter, c.polish, c.unfreeze, c.guard) == (4, 0.05, 30, 220, 0, 0, 10.0)
    assert c.probe == dl.Probe(kind="mean", every=5, uniform=0, chains=512, near=256, draws=256, replicas=2,
                               freeze="floor")
    assert (c.states.n_new, c.states.fitted, c.states.buffer, c.states.burn, c.states.adv, c.states.adv_after,
            c.states.random) == (8192, 16384, 65536, 50, 4, 0, "perturb")
    assert c.par.M == 20.0 and c.Nbar == 15
    for cfg in (a, b, c):
        q = dl.quick(cfg)
        assert (q.width, q.max_iter, q.draws, q.states.n_new, q.states.fitted) == (32, 3, 8, 512, 1024)
        assert q.schedule == cfg.schedule and q.table == cfg.table and q.polish == min(cfg.polish, 1)
    with pytest.raises(ValueError):
        dl.Config(Nbar=4, schedule="anneal")


# ===================================================================================================== notebooks
def _function(path, name):
    tree = ast.parse(Path(path).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            node.body = [b for b in node.body if not (isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant))]
            return ast.dump(ast.Module(body=node.body, type_ignores=[]))
    return None


@pytest.mark.parametrize("nb, fn, module", [("03", "new_states", TS), ("04", "profit_jax", G)])
def test_inline_copies(nb, fn, module):
    """The function `new_states` of notebook 03 and the function `profit_jax` of notebook 04 have the bodies of
    the package's functions of the same name (`training_states.table_states`'s inner new_states,
    `static_game.profit_jax`), up to docstrings."""
    hits = sorted((ROOT / "tutorials").glob(f"{nb}_*.py"))
    if not hits:
        pytest.skip(f"notebook {nb} does not exist yet")
    mine = _function(hits[0], fn)
    assert mine is not None and mine == _function(module.__file__, fn)


# ===================================================================================================== runtimes
def test_paper_runtimes():
    """`data/paper_runtimes.json` has its sources and the hash of DATA.md; the paper's rounded numbers follow from it: 16
    to 17 days for the conventional method at M = 20 (extrapolated) and 8.1 minutes for the deep learning method
    there."""
    rt = data.paper_runtimes()
    for k in ("sources", "conventional", "nn_table", "nn_no_table", "extrapolated", "firms_mean"):
        assert k in rt, k
    h = data.verify_hashes()
    assert "paper_runtimes.json" in h and h["paper_runtimes.json"][2]
    ext = {int(r["M"]): r for r in rt["extrapolated"]}
    days = [ext[20]["seconds_low"] / 86400, ext[20]["seconds_high"] / 86400]
    assert 16 <= round(days[0], 1) and round(days[1], 1) <= 17.2 and ext[20]["Nbar"] == 13
    m20 = [r for r in rt["nn_no_table"] if r["M"] == 20][0]
    assert round(m20["seconds"] / 60, 1) == 8.1


# ===================================================================================================== QUICK
def test_quick_mode_never_raises_statistical_checks(monkeypatch, capsys):
    """With DEEPIO_QUICK=1 and DEEPIO_STRICT=1, a failed statistical check prints "(QUICK: not checked)" and
    does not raise, while a failed deterministic check raises; without QUICK the statistical check raises under
    STRICT."""
    monkeypatch.setenv("DEEPIO_STRICT", "1")
    monkeypatch.setenv("DEEPIO_QUICK", "1")
    assert checks.report("a statistical check", 2.0, 1.0, kind="statistical")
    assert "(QUICK: not checked)" in capsys.readouterr().out
    with pytest.raises(AssertionError):
        checks.report("a deterministic check", 2.0, 1.0)
    monkeypatch.delenv("DEEPIO_QUICK")
    with pytest.raises(AssertionError):
        checks.report("a statistical check", 2.0, 1.0, kind="statistical")
