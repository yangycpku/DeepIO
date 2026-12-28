"""The deep learning method (deepio.dl): benchmark cases with known solutions, the progress line and checkpoints."""
from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from deepio import accuracy as A, checks, conventional as C, dl, nn, training_states as TS
from deepio.states import state_space

F64 = jnp.float64


def W_tables_of_iteration(sp, W):
    """W0 and Delta W tables (S, K + 1) from the rows of an iteration's info["W"] (R, 2)."""
    W0, dW = sp.empty_table(), sp.empty_table()
    W0[sp.row_state, sp.row_level] = W[:, 0]
    dW[sp.row_state, sp.row_level] = W[:, 1] - W[:, 0]
    return W0, dW


def small(cfg, **kw):
    """A design with few industries and monitored states, for tests on the CPU."""
    return replace(cfg, states=replace(cfg.states, n_chains=16, burn=2),
                   probe=replace(cfg.probe, uniform=64, chains=16), **kw)


@pytest.mark.parametrize("start", ["package", "mpe"])
def test_targets_equal_an_iteration(par, table4, exact4, start):
    """`dl.targets` with `conventional.table_value_fn(V)` and the decisions of a table equals `iteration_numpy`'s
    info["W"] at every state vector, exiting ones included (relative 1e-12, float64). V, x, chi: three iterations from
    the package's start at Nbar = 4 (not a fixed point; no firm exits there yet), and, so that exiting rows are
    exercised, the shipped MPE's x and chi with its V raised by 1 percent; lambda from the same V and x."""
    sp = table4.space
    if start == "package":
        V, x, chi = C.initial_values(4, par)
        for _ in range(3):
            V, x, chi, _, _ = C.iteration_numpy(V, x, chi, table4)
    else:
        V, x, chi = np.where(sp.occupied, exact4.V * 1.01, exact4.V), exact4.x, exact4.exit
        V[:, 0] = par.phi
        assert chi.sum() > 0
    W_ref = C.iteration_numpy(V, x, chi, table4)[4]["W"]
    lam, _ = C.entry_numpy(V, x, table4)
    dec = A.decisions_from_table(C.Solution(4, par, V, x, chi, lam), sp.s)
    W0, W1 = jax.jit(lambda: dl.targets(C.table_value_fn(V, 4, par.K), dec, jnp.asarray(sp.s, jnp.int32),
                                        jnp.asarray(sp.row_level, jnp.int32), jnp.asarray(sp.row_state, jnp.int32),
                                        dl.profit_from_table(4, par, F64), par, 4))()
    gap = max(np.max(np.abs(np.asarray(W0) - W_ref[:, 0]) / np.abs(W_ref[:, 0])),
              np.max(np.abs(np.asarray(W1) - W_ref[:, 1]) / np.abs(W_ref[:, 1])))
    checks.report(f"targets vs iteration_numpy W ({start}), relative", gap, 1e-12)


def test_decisions_equal_an_iteration(par, table4, exact4):
    """`decisions` with `table_continuation` of iteration_numpy's info["W"] at the shipped Nbar = 4 MPE equals that
    iteration's V', x', chi' (relative 1e-12) and the entry decisions of the next iteration, read at the post-exit
    states."""
    sp = exact4.space
    V2, x2, chi2, _, info = C.iteration_numpy(exact4.V, exact4.x, exact4.exit, table4)
    W0, dW = W_tables_of_iteration(sp, info["W"])
    W_fn = A.table_continuation(W0, dW, 4, par.K)
    d = jax.jit(lambda: dl.decisions(W_fn, jnp.asarray(sp.s, jnp.int32), dl.profit_from_table(4, par, F64),
                                     par, 4))()
    occ = sp.occupied
    checks.report("V-hat vs iteration V', relative", np.max(np.abs(np.asarray(d.V) - V2)[occ] / np.abs(V2[occ])),
                  1e-12)
    assert np.max(np.abs(np.asarray(d.x) - np.nan_to_num(x2))[occ]) < 1e-12 * np.nanmax(x2)
    assert np.array_equal(np.asarray(d.exit) & occ, chi2)
    lam3, Ve3 = C.entry_numpy(V2, x2, table4)
    j = sp.index(np.asarray(d.s_post))
    assert np.array_equal(np.asarray(d.entry), lam3[j])
    ok = ~np.isnan(Ve3[j])
    assert np.max(np.abs(np.asarray(d.Ve)[ok] - Ve3[j][ok])) < 1e-12 * np.nanmax(Ve3)
    # accuracy.tables: the same decisions as a conventional.Solution, entry at every state read as a post-exit state
    sol = A.tables(W_fn, 4, par)
    r = checks.compare(sol, C.Solution(4, par, V2, x2, chi2, lam3))
    assert r["V_rel"] < 1e-12 and r["x_abs"] < 1e-12 * np.nanmax(x2) and r["exit_diff"] == 0 and r["entry_diff"] == 0
    assert np.nanmax(np.abs(sol.info["Ve"] - Ve3)) < 1e-12 * np.nanmax(Ve3)


def test_plateau_rule():
    """The plateau rule of the staircase on synthetic residuals: cuts and the stop at the hand-computed
    iterations, no cut in the 2 x 8 iterations after a cut, the peak never below the floor."""
    cfg = dl.Config(Nbar=4)

    def run(seq, cfg):
        peak, last, stats, cuts = cfg.lr_peak, 0, [], []
        for r in seq:
            stats.append(r)
            new, last, stop = dl.plateau(stats, last, peak, len(stats), cfg)
            if new != peak:
                cuts.append((len(stats), new))
            peak = new
            assert peak >= cfg.lr_floor
            if stop:
                return cuts, len(stats)
        return cuts, None
    cuts, stop = run([1.0] * 200, cfg)
    assert [c[0] for c in cuts] == [16, 32, 48, 64] and stop == 80
    assert np.allclose([c[1] for c in cuts], [3e-4, 9e-5, 2.7e-5, 1e-5])
    cuts, stop = run([0.8 ** j for j in range(200)], cfg)            # a falling residual: no cut, no stop
    assert cuts == [] and stop is None
    cuts, stop = run([1.0] * 200, replace(cfg, min_iter=100))        # at the floor, the stop waits for min_iter
    assert [c[0] for c in cuts] == [16, 32, 48, 64] and stop == 100


def assign_fit(params, opt_state, batch, peak, cfg, key):
    """A fit for tables: params = dict(W0, dW) tables take the targets at the rows (value iteration on the
    continuation values)."""
    n = int(batch.n)
    i, o = np.asarray(batch.state)[:n], np.asarray(batch.own)[:n]
    return dict(W0=params["W0"].at[i, o].set(batch.W0t[:n]), dW=params["dW"].at[i, o].set(batch.dWt[:n])), \
        opt_state, 0.0


def test_value_iteration_on_tables(par):
    """`dl.solve` with `table_continuation` and an assignment as the fit (value iteration on the continuation
    values, float64, every state, exact expectations) converges to the conventional fixed point at Nbar = 3: sup
    relative gap below 1e-8 after at most 300 iterations."""
    Nbar = 3
    sp = state_space(Nbar, par.K)
    occ = sp.occupied
    params = dict(W0=jnp.asarray(np.where(occ, par.phi, np.nan)), dW=jnp.asarray(np.where(occ, 0.0, np.nan)))
    cfg = small(dl.profit_table_design(Nbar, every_state=True), min_iter=0, max_iter=300, polish=0, unfreeze=0)
    run = dl.build(cfg)
    setup = replace(run.setup, continuation=lambda p, sc: A.table_continuation(p["W0"], p["dW"], Nbar, par.K))
    run = replace(run, setup=setup, probe_setup=setup, profit_fn=dl.profit_from_table(Nbar, par, F64),
                  fit_fn=assign_fit)
    res = dl.solve(cfg, run=run, init_params=params)
    sol = A.tables(A.table_continuation(res.params["W0"], res.params["dW"], Nbar, par.K), Nbar, par)
    r = checks.compare(sol, C.solve(Nbar, par, tol=1e-12))
    checks.report(f"value iteration on tables vs conventional, Nbar = 3, sup relative gap ({res.st.it} "
                  f"iterations, {res.status})", r["V_rel"], 1e-8)
    assert r["exit_diff"] == 0 and r["entry_diff"] == 0
    assert res.history[-1]["res"] < 1e-8


def test_guard_restores_the_iteration(par):
    """A fit whose targets are multiplied by 100 in iteration 12 trips the guard: the run restores Phi^12 and
    the Adam state bit for bit, halves the peak, records one guard event, goes on (no stop on rejections) and counts
    the rejected iteration toward max_iter."""
    cfg = small(dl.profit_table_design(3, every_state=True), width=64, steps=48, guard=10.0, max_iter=15, min_iter=0,
                polish=0, unfreeze=0)
    calls = {"n": 0}

    def fit_fn(params, opt_state, batch, peak, cfg, key):
        if calls["n"] == 12:
            batch = replace(batch, t0=batch.t0 * 100.0, t1=batch.t1 * 100.0)
        calls["n"] += 1
        return dl.fit(params, opt_state, batch, peak, cfg, key)
    snaps = []
    res = dl.solve(cfg, run=replace(dl.build(cfg), fit_fn=fit_fn),
                   callback=lambda st, rec: snaps.append((st.params, st.opt_state, st.peak)))
    h = res.history
    assert [r["guard"] for r in h].count(True) == 1 and h[12]["guard"] and "res" not in h[12]
    same = lambda a, b: all(np.array_equal(np.asarray(x), np.asarray(y))            # noqa: E731
                            for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))
    assert same(snaps[12][0], snaps[11][0]) and same(snaps[12][1], snaps[11][1])
    assert snaps[12][2] == 0.5 * snaps[11][2]
    assert len(h) == 15 and not h[13]["guard"] and res.status == "max_iter" and res.timing["guards"] == 1


def test_guard_goes_back_after_three_rejections(par, tmp_path):
    """Bad NN parameters (all multiplied by 3) after the accepted iteration 12 make every later fit fail. With guard_max
    out of reach the run rejects every iteration from then on and halves its rate each time. With the default it goes
    back after three rejections, at iteration 15, to the parameters and the Adam state after iteration 11, the last one
    whose next fit was accepted, at half the rate from before the rejections, and accepts every later iteration. A run
    resumed from a checkpoint after two rejections does the same. A checkpoint from before the package had this step
    has no count and no iteration to go back to: after three more rejections the run goes on from its parameters."""
    cfg = small(dl.profit_table_design(3, every_state=True), width=64, steps=48, guard=10.0, max_iter=20, min_iter=0,
                polish=0, unfreeze=0)
    same = lambda a, b: all(np.array_equal(np.asarray(x), np.asarray(y))            # noqa: E731
                            for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))
    rejected = lambda res: [r["it"] for r in res.history if r["guard"]]             # noqa: E731

    def solve(cfg, st=None, snaps=None):
        calls = {"n": 0 if st is None else st.it}

        def fit_fn(params, opt_state, batch, peak, cfg, key):
            params, opt_state, loss = dl.fit(params, opt_state, batch, peak, cfg, key)
            if calls["n"] == 12:
                params = jax.tree_util.tree_map(lambda a: 3.0 * a, params)
            calls["n"] += 1
            return params, opt_state, loss

        def callback(st, rec):
            if snaps is not None:
                snaps.append((st.params, st.opt_state, st.peak))
                if rec["it"] == 14:
                    dl.save_state(tmp_path / "st.pkl", st)
        return dl.solve(cfg, run=replace(dl.build(cfg), fit_fn=fit_fn), st=st, callback=callback)

    stuck = solve(replace(cfg, guard_max=10 ** 6))
    assert rejected(stuck) == list(range(13, 20)) and stuck.st.peak == stuck.history[13]["peak"] * 0.5 ** 7
    snaps = []
    res = solve(cfg, snaps=snaps)
    h = res.history
    assert rejected(res) == [13, 14, 15] and len(h) == 20 and res.status == "max_iter"
    assert [r.get("back_to") for r in h[13:16]] == [None, None, 11]
    assert same(snaps[15][:2], snaps[11][:2]) and not same(snaps[14][0], snaps[11][0])
    assert snaps[15][2] == 0.5 * h[13]["peak"] and h[-1]["res"] < h[11]["res"]
    assert dl.progress_line(h[15]).endswith("GUARD, back to it 11")
    again = solve(cfg, st=dl.load_state(tmp_path / "st.pkl"))
    assert rejected(again) == [13, 14, 15] and same(again.params, res.params)
    old = solve(cfg, st=replace(dl.load_state(tmp_path / "st.pkl"), rejected=0, good=None))
    assert rejected(old) == [13, 14, 15, 16, 17] and old.history[17]["back_to"] is None


def test_guard_bookkeeping(par, monkeypatch):
    """The rule with prescribed fit losses (1, and 100 or NaN for a bad fit) and a training residual at even iterations.
    The NaN at iteration 7 is a single rejection. The bad fits at 11, 12 and 13 send the run back to iteration 8:
    iteration 9 has no residual, and the next fit from iteration 10 failed. The accepted losses come back too, so the
    bad fits at 14, 15 and 16 are rejected and the run comes back to iteration 8 again, now with an empty list, and the
    loss of 100 at 17 is accepted. The rate halves at every rejection. After going back it is the floor, 1e-5, because
    half the rate from before the rejections is lower."""
    cfg = small(dl.profit_table_design(3, every_state=True), width=8, steps=8, guard=10.0, lr_peak=3e-5, max_iter=20,
                min_iter=0, polish=0, unfreeze=0, schedule="decay")
    cfg = replace(cfg, probe=replace(cfg.probe, every=2))
    calls = {"n": 0}

    def fit_fn(params, opt_state, batch, peak, cfg, key):
        k = calls["n"]
        calls["n"] += 1
        params = jax.tree_util.tree_map(lambda a: jnp.full_like(a, 0.01 * k), params)
        return params, opt_state, np.nan if k == 7 else 100.0 if 11 <= k <= 17 else 1.0

    def probe(st, cfg, run, params, key):
        return dict(res=1.0 + st.it, dV_rel=0.0), None
    monkeypatch.setattr(dl, "probe", probe)
    now = []       # after each iteration: the iteration its parameters come from and the number of accepted losses
    res = dl.solve(cfg, run=replace(dl.build(cfg), fit_fn=fit_fn), callback=lambda st, rec: now.append(
        (round(float(st.params["n0"][0][1][0]) / 0.01), len(st.accepted))))
    h = res.history
    assert [r["it"] for r in h if r["guard"]] == [7, *range(11, 17)]
    assert [r["it"] for r in h if r.get("back_to") == 8] == [13, 16]
    assert [k for k, _ in now] == [0, 1, 2, 3, 4, 5, 6, 6, 8, 9, 10, 10, 10, 8, 8, 8, 8, 17, 18, 19]
    assert [n for _, n in now] == [1, 2, 3, 4, 5, 6, 7, 7, 8, 9, 10, 10, 10, 8, 8, 8, 0, 1, 2, 3]
    assert np.allclose([r["peak"] for r in h], [3e-5] * 8 + [1.5e-5] * 4 + [7.5e-6, 3.75e-6, 1e-5, 5e-6, 2.5e-6]
                       + [1e-5] * 3, rtol=1e-12)


def inline_loop(cfg):
    """Algorithm 2 written out for the every-state design (what notebook 02 shows): policies (line 3), targets as
    `conventional.bellman` with V-hat^j (line 4), Adam as `optax.scale_by_adam` (float32 decay rates) with
    params - lr * update in `inner` chunks from the peak to the floor (line 5), the industries moving under the new
    NNs, the training residual at the monitored states and the plateau rule (line 7), then the polish (exit and entry
    from a frozen copy) and one ordinary iteration."""
    par, Nbar, K = cfg.par, cfg.Nbar, cfg.par.K
    prof, sc = dl.profit_from_table(Nbar, par), dl.scales_from_table(Nbar, par)
    setup = dl.Setup(par, Nbar, sc)                                       # exact expectations
    states = state_space(Nbar, K).s.astype(np.int32)
    own, state, valid = dl.rows_of(states, Nbar)
    own, state = own[valid], state[valid]
    R = len(own)
    cap, blk = dl.bucket(R, setup.block(), fixed=True)
    own_p = jnp.asarray(np.concatenate([own, np.repeat(own[:1], cap - R)]))
    state_p = jnp.asarray(np.concatenate([state, np.repeat(state[:1], cap - R)]))
    rng = np.random.default_rng(cfg.seed + 104729)                         # monitored: uniform states, drawn once
    uniform = states[np.sort(rng.choice(len(states), min(cfg.probe.uniform, len(states)), replace=False))]
    key, k0 = jax.random.split(jax.random.PRNGKey(cfg.seed))
    params = nn.init(k0, nn.NNConfig(cfg.width, cfg.depth), K)
    adam = optax.scale_by_adam(b1=np.float32(0.9), b2=np.float32(0.999))     # float32 whether or not x64 is on
    opt_state = adam.init(params)

    @partial(jax.jit, static_argnames=("nsteps",))
    def adam_steps(params, opt_state, data, n, key, lr, nsteps):
        with jax.default_matmul_precision("highest"):
            def step(carry, k):
                p, s = carry
                idx = jax.random.randint(k, (cfg.batch,), 0, n, dtype=jnp.int32)
                loss, g = jax.value_and_grad(nn.loss)(p, {name: a[idx] for name, a in data.items()})
                u, s = adam.update(g, s, p)
                return (jax.tree_util.tree_map(lambda a, b: a - lr * b, p, u), s), loss
            (params, opt_state), ls = jax.lax.scan(step, (params, opt_state), jax.random.split(key, nsteps))
        return params, opt_state, ls
    peak, stats, last, chains, frozen, phase, left, it, hist = cfg.lr_peak, [], 0, None, None, "train", 0, 0, []
    cs = cfg.states
    while True:
        key, k_st, k_dec, k_tgt, k_fit, k_adv, k_pr = jax.random.split(key, 7)
        dec = dl.decisions_at(params, states, k_dec, prof, setup, frozen)                      # line 3
        W0t, W1t = dl.targets_at(params, dec, jnp.asarray(states), own_p, state_p, k_tgt, prof, setup, blk,
                                 policy_params=frozen)                                         # line 4
        batch = dl.make_batch(jnp.asarray(states), own_p, state_p, W0t, W1t, sc, R)            # line 5
        lo = min(cfg.lr_floor, peak)
        rates = [peak * (lo / peak) ** (j / (cfg.inner - 1)) for j in range(cfg.inner)]
        new, losses = params, []
        for lr, k in zip(rates, jax.random.split(k_fit, cfg.inner)):
            new, opt_state, ls = adam_steps(new, opt_state, batch.arrays(), batch.n, k, jnp.asarray(lr, jnp.float32),
                                            nsteps=cfg.steps // cfg.inner)
            losses.append(ls)
        ls = jnp.concatenate(losses)
        sim = lambda s, k: dl.step_at(new, s, k, prof, setup)                    # noqa: E731
        k_burn, k_a = jax.random.split(k_adv)                                    # the industries move on
        if chains is None:
            chains, _ = TS.advance(TS.start(cs.n_chains, par), sim, k_burn, cs.burn)
        chains, _ = TS.advance(chains, sim, k_a, cs.adv_after)
        H = np.concatenate([uniform, chains[:cfg.probe.chains]])                 # line 7: the training residual
        res = dl.probe_stat(dl.residual(new, H, k_pr, prof, setup), "max", len(uniform))["res"]
        params, it = new, it + 1
        hist.append(dict(phase=phase, peak=peak, res=res, loss=float(ls[-max(1, ls.shape[0] // 10):].mean())))
        if phase == "train":
            stats.append(res)
            peak, last, stop = dl.plateau(stats, last, peak, it, cfg)
            if stop or it >= cfg.max_iter:
                phase, left, frozen, peak = "polish", cfg.polish, params, cfg.polish_lr
            continue
        left -= 1
        if left == 0 and phase == "polish":
            phase, left, frozen = "ordinary", cfg.unfreeze, None
        elif left == 0:
            return params, hist


def test_inline_loop_equals_solve(par):
    """The loop written out and `dl.solve` at Nbar = 4 (every state, width 32, 96 Adam steps in 8 chunks, a
    plateau window of 2 with a required drop of 50 percent from the peak 3e-5, so that one cut and the stop at the
    floor come within about 10 iterations; then a polish of 1 + 1): the same parameters (relative 1e-6) and the same
    history (phases, rates, residuals and losses)."""
    cfg = dl.profit_table_design(4, every_state=True)
    cfg = replace(cfg, width=32, steps=96, window=2, drop=0.5, lr_peak=3e-5, min_iter=0, max_iter=14, polish=1,
                  unfreeze=1, states=replace(cfg.states, n_chains=64, burn=5),
                  probe=replace(cfg.probe, uniform=256, chains=64))
    p_inline, hist = inline_loop(cfg)
    res = dl.solve(cfg)
    for a, b in zip(jax.tree_util.tree_leaves(p_inline), jax.tree_util.tree_leaves(res.params)):
        assert np.max(np.abs(np.asarray(a) - np.asarray(b))) <= 1e-6 * max(np.abs(np.asarray(b)).max(), 1e-30)
    assert [h["phase"] for h in hist] == [r["phase"] for r in res.history]
    assert [h["peak"] for h in hist] == [r["peak"] for r in res.history]
    for h, r in zip(hist, res.history):
        assert abs(h["res"] - r["res"]) <= 1e-6 * r["res"] and abs(h["loss"] - r["loss_last"]) <= 1e-6 * r["loss_last"]
    peaks = [r["peak"] for r in res.history if r["phase"] == "train"]
    print(f"{len(res.history)} iterations, status {res.status}, peaks {sorted(set(peaks), reverse=True)}")
    assert res.status == "plateau" and len(set(peaks)) == 2 and min(peaks) == cfg.lr_floor
    assert [r["phase"] for r in res.history][-2:] == ["polish", "ordinary"]


def test_sampled_states_trace_once(par):
    """With the table design's training states at Nbar = 4 (sampled expectations), once the buffer holds
    `fitted` states, ten more iterations add at most one trace per jitted function."""
    cfg = dl.profit_table_design(4)
    cfg = replace(cfg, width=32, steps=16, inner=2, batch=128, draws=8, max_iter=1000,
                  states=replace(cfg.states, n_new=512, n_chains=128, adv=2, burn=5, buffer=2048, fitted=1024),
                  probe=replace(cfg.probe, uniform=256, chains=128))
    run = dl.build(cfg)
    st = dl.init_state(cfg)
    while st.aux is None or len(st.aux["buffer"]) < cfg.states.fitted:
        st, rec = dl.iterate(st, cfg, run)
    before = dict(dl.TRACES)
    for _ in range(10):
        st, rec = dl.iterate(st, cfg, run)
        assert rec["states"] <= cfg.states.fitted and np.isfinite(rec["res"])
    extra = {k: dl.TRACES[k] - before.get(k, 0) for k in dl.TRACES}
    assert all(v <= 1 for v in extra.values()), extra
    assert len(st.aux["buffer"]) <= cfg.states.buffer


def test_polish_freezes_exit_and_entry(par):
    """After the stop the polish takes exit and entry from the copy of the NNs at the stop: the phases are
    train, train, polish, polish, ordinary; the copy is the parameters at the stop; with it as the policy, exit and
    entry at every state equal the copy's own decisions while investment follows the current NNs; and V-hat at the
    successors is phi exactly where the copy exits."""
    Nbar = 3
    cfg = small(dl.profit_table_design(Nbar, every_state=True), width=16, steps=48, min_iter=0, max_iter=2, polish=2,
                unfreeze=1)
    frozen = []
    res = dl.solve(cfg, callback=lambda st, rec: frozen.append(st.frozen))
    assert [r["phase"] for r in res.history] == ["train", "train", "polish", "polish", "ordinary"]
    assert res.status == "max_iter" and frozen[1] is res.params_stop and frozen[2] is res.params_stop
    assert frozen[-1] is None
    run = dl.build(cfg)
    S = jnp.asarray(state_space(Nbar, par.K).s, jnp.int32)
    key = jax.random.PRNGKey(0)
    d = dl.decisions_at(res.params, S, key, run.profit_fn, run.setup, res.params_stop)
    df = dl.decisions_at(res.params_stop, S, key, run.profit_fn, run.setup)
    dn = dl.decisions_at(res.params, S, key, run.profit_fn, run.setup)
    assert np.array_equal(np.asarray(d.exit), np.asarray(df.exit))
    assert np.array_equal(np.asarray(d.entry), np.asarray(df.entry))
    occ = np.asarray(S[:, 1:] > 0)
    stay = occ & ~np.asarray(df.exit)[:, 1:]
    assert np.array_equal(np.asarray(d.x)[:, 1:][stay], np.asarray(dn.x)[:, 1:][stay])
    sp = state_space(Nbar, par.K)
    own, s = jnp.asarray(sp.row_level, jnp.int32), jnp.asarray(sp.s[sp.row_state], jnp.int32)
    vf = dl.vhat_fn(run.setup.W_fn(res.params), run.profit_fn, par, policy_W_fn=run.setup.W_fn(res.params_stop))
    v_frz = np.asarray(dl.vhat_fn(run.setup.W_fn(res.params_stop), run.profit_fn, par)(own, s))
    v = np.asarray(vf(own, s))
    assert np.all(v[v_frz <= par.phi] == np.float32(par.phi))


def test_progress_line_shows_the_residual(par, capsys):
    """The progress line of `dl.solve` when the training residual is computed every 5 iterations, as in the design
    without a table (here with a table at Nbar = 3, width 16, for speed). With verbose = 10 the lines fall on
    iterations with a residual (0 and 10) and show it; with verbose = 4 the lines at 4 and 8 show the residual of
    iterations 0 and 5 and say so; the last line (iteration 11, max_iter) has its own; no line prints NaN. The
    staircase, which reads the residual of every iteration, refuses probe.every > 1."""
    cfg = small(dl.profit_table_design(3, every_state=True), width=16, steps=16, inner=1, schedule="decay",
                min_iter=0, max_iter=12, polish=0, unfreeze=0)
    cfg = replace(cfg, probe=replace(cfg.probe, every=5))
    for verbose, want in ((10, {0: 0, 10: 10, 11: 11}), (4, {0: 0, 4: 0, 8: 5, 11: 11})):
        capsys.readouterr()
        res = dl.solve(cfg, verbose=verbose)
        lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("it ")]
        assert res.status == "max_iter" and [r["it"] for r in res.history if "res" in r] == [0, 5, 10, 11]
        got = {}
        for ln in lines:
            assert "nan" not in ln, ln
            it = int(ln.split()[1])
            src = int(ln.split("(it ")[1].split(")")[0]) if "(it " in ln else it
            assert f"res {res.history[src]['res']:.2e} dV {res.history[src]['dV_rel']:.1e}" in ln, ln
            got[it] = src
        assert got == want, (verbose, got)
    with pytest.raises(ValueError, match="probe.every"):
        replace(dl.profit_table_design(3), probe=dl.Probe(every=5))


def test_state_checkpoint_roundtrip(par, tmp_path):
    """save_state / load_state: a resumed run makes the same next iteration as an uninterrupted one."""
    cfg = small(dl.profit_table_design(3, every_state=True), width=32, steps=16, max_iter=2, min_iter=0, polish=0,
                unfreeze=0)
    r2 = dl.solve(cfg)
    r1 = dl.solve(replace(cfg, max_iter=1))
    dl.save_state(tmp_path / "st.pkl", r1.st)
    r2b = dl.solve(cfg, st=dl.load_state(tmp_path / "st.pkl"))
    for a, b in zip(jax.tree_util.tree_leaves(r2.params), jax.tree_util.tree_leaves(r2b.params)):
        assert np.allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-7)
    assert r2b.st.it == 2
