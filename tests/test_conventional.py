"""The conventional method: closed forms, the exit order, NumPy against JAX, and the fixed point against the
research solutions shipped in data/."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from deepio import checks, conventional as C, data, params as P


def test_investment_closed_form(par):
    """Equation (x): x = max{0, (sqrt(beta a DeltaW) - 1) / a}, and rho(x) is the returned success probability."""
    dW = np.linspace(-5.0, 50.0, 1001)
    x, rho = C.invest(dW, np.zeros_like(dW), par)
    expect = np.maximum(0.0, (np.sqrt(par.beta * par.a * np.maximum(dW, 0.0)) - 1.0) / par.a)
    assert np.max(np.abs(x - expect)) < 1e-12
    assert np.max(np.abs(rho - C.rho_of(x, par))) < 1e-12


def test_exit_order():
    """A firm exits if staying is worth at most phi on its level or on any higher level of its state."""
    phi = 0.1
    v = np.full((2, 20), np.nan)
    occ = np.zeros((2, 20), bool)
    occ[:, [3, 7, 9]] = True
    v[0, [3, 7, 9]] = [5.0, 0.05, 2.0]            # the firm on 7 exits, so the firm on 3 exits too
    v[1, [3, 7, 9]] = [0.1, 3.0, 2.0]             # only the lowest firm exits (a tie with phi counts as exit)
    chi = C.exit_cascade(v, occ, phi)
    assert chi[0].nonzero()[0].tolist() == [3, 7]
    assert chi[1].nonzero()[0].tolist() == [3]


def perturbed_table(sol, seed=0):
    """A table far from any fixed point, as in notebooks 00 and 01: the exact MPE with every V - phi multiplied by a
    random factor in [-1, 1.5] (so that some values fall below phi) and every investment by one in [0.5, 1.5]; the
    input exit policy is the package's exit order applied to these values."""
    rng = np.random.default_rng(seed)
    par = sol.par
    V = par.phi + (sol.V - par.phi) * rng.uniform(-1.0, 1.5, sol.V.shape)
    V[:, 0] = par.phi
    return V, sol.x * rng.uniform(0.5, 1.5, sol.x.shape), C.exit_cascade(V, sol.space.occupied, par.phi)


@pytest.mark.parametrize("method", ["fast", "generic"])
def test_jax_iteration_equals_numpy(table4, exact4, method):
    """One JAX iteration (precomputed successors, or `bellman` with a table lookup) equals the NumPy iteration."""
    V, x, chi = perturbed_table(exact4)
    ref = C.iteration_numpy(V, x, chi, table4)
    assert 0 < ref[3].sum() < len(ref[3])                                 # some post-exit states have entry
    assert ((ref[2] != chi) & table4.space.occupied).sum() > 0            # the iteration changes exit decisions
    out = C.JaxIteration(table4, method=method, chunk=2048)(*(jnp.asarray(a) for a in (V, x, chi)))
    out = [np.asarray(a) for a in out]
    scale = np.nanmax(np.abs(ref[0]))
    checks.report(f"JAX ({method}) vs NumPy iteration, sup |dV| / max |V|", np.nanmax(np.abs(out[0] - ref[0])) / scale,
                  checks.TOL_SAME_ITERATION)
    assert np.nanmax(np.abs(out[1] - ref[1])) < checks.TOL_SAME_ITERATION * scale
    assert np.array_equal(out[2], ref[2]) and np.array_equal(out[3], ref[3])


def test_bellman_takes_any_value_function(par):
    """`bellman` with a callable value function: a constant V gives W(0) = W(1) = V and no investment."""
    sp = C.state_space(3, par.K)
    rows = np.arange(0, sp.R, 7)
    own, s = sp.row_level[rows], sp.s[sp.row_state[rows]].astype(np.int32)
    zero = jnp.zeros(s.shape)
    out = C.bellman(lambda o, st: jnp.full(o.shape, 2.0), own, s, zero + 0.3, zero.astype(bool),
                    jnp.full(len(rows), 0.5), jnp.ones(len(rows)), par, 3)
    W1, W0 = np.asarray(out['W1']), np.asarray(out['W0'])
    # a firm on level 1 that is hit by the shock falls to 0 and gets phi instead of 2
    p_out = np.where(own == 1, par.delta, 0.0)
    assert np.max(np.abs(W0 - (2.0 * (1 - p_out) + par.phi * p_out))) < 1e-12
    assert np.max(np.abs(W1 - 2.0)) < 1e-12


def test_fixed_point_nbar4(par, exact4):
    """The cap loop in NumPy to 1e-8 reaches the research fixed point at M = 5, Nbar = 4."""
    sol = C.solve_caps(4, par, tol=P.TOL_TIGHT)[-1]
    r = checks.compare(sol, exact4)
    checks.report("NumPy fixed point vs research, Nbar = 4, sup |dV|", r['V_abs'], checks.TOL_SAME_FIXED_POINT)
    assert r['exit_diff'] == 0 and r['entry_diff'] == 0
    assert r['x_abs'] < 1e-6


@pytest.mark.parametrize("Nbar", [4, 5])
def test_package_rules_leave_the_mpe_unchanged(Nbar):
    """At the shipped MPE the exit order forces no exit, and the entry state of the package differs from that of
    equation (W) only where no entrant fits next to the firm (Appendix B.2)."""
    r = checks.package_rules(data.load_solution(Nbar))
    assert r['forced_exits'] == 0 and r['entry_differ_with_room'] == 0
    assert r['exits_at_post'] == 0 and r['x_post_gap'] < 1e-12


def test_package_rules_nbar6():
    """The entry-state rule and x(l, s^x) = x(l, s) at the shipped Nbar = 6 MPE (the exit order needs an iteration
    there, which takes minutes in NumPy, so it is checked at Nbar = 4 and 5 only)."""
    r = checks.package_rules(data.load_solution(6), exit_order=False)
    assert r['entry_differ_with_room'] == 0
    assert r['exits_at_post'] == 0 and r['x_post_gap'] < 1e-12


def test_one_iteration_from_research_nbar5():
    """One iteration from the shipped Nbar = 5 table moves the values by about the research tolerance (1e-8)."""
    sol = data.load_solution(5)
    r = checks.one_iteration(sol)
    checks.report("one iteration from the research fixed point, Nbar = 5, sup |dV|", r['V_abs'], 2 * P.TOL_TIGHT)
    assert r['exit_diff'] == 0 and r['entry_diff'] == 0


def test_one_generic_jax_iteration_from_research_nbar6(par):
    """One iteration of the generic JAX path (the Bellman step with a table lookup, the path the deep learning method
    calls with NNs) from the shipped Nbar = 6 MPE moves the values by about the research tolerance (1e-8) and changes
    no decision. About 20 s on a laptop CPU; the profit table suffices, so no successor index is built."""
    sol = data.load_solution(6)
    r = checks.one_iteration(sol, tab=C.make_table(6, par, successors=False), backend="generic")
    checks.report("one generic JAX iteration from the research fixed point, Nbar = 6, sup |dV|", r['V_abs'],
                  2 * P.TOL_TIGHT)
    assert r['exit_diff'] == 0 and r['entry_diff'] == 0


def test_jax_cap_loop_equals_numpy(par):
    """The cap loop in JAX makes the iterations of the cap loop in NumPy: the same number of iterations at every cap
    and the same tables up to round-off (test_jax_fixed_point_nbar4 checks the JAX fixed point at Nbar = 4)."""
    jax_caps, numpy_caps = C.solve_caps(3, par, backend="jax"), C.solve_caps(3, par, backend="numpy")
    assert [s.info['iterations'] for s in jax_caps] == [s.info['iterations'] for s in numpy_caps]
    r = checks.compare(jax_caps[-1], numpy_caps[-1])
    checks.report("JAX vs NumPy cap loop, Nbar = 3, sup |dV| / max |V|", r['V_rel'], checks.TOL_SAME_ITERATION)
    assert r['exit_diff'] == 0 and r['entry_diff'] == 0


def test_jax_fixed_point_nbar4(par, exact4):
    """The cap loop in JAX, stopped at 1e-5 and continued to 1e-8, reaches the research fixed point at M = 5,
    Nbar = 4 (the check that notebook 01 ran before the trim of 2026-12-04)."""
    last = C.solve_caps(4, par, backend="jax")[-1]
    sol = C.solve(4, par, tol=P.TOL_TIGHT, start=(last.V, last.x, last.exit), backend="jax")
    r = checks.compare(sol, exact4)
    checks.report("JAX fixed point vs research, Nbar = 4, sup |dV|", r['V_abs'], checks.TOL_SAME_FIXED_POINT)
    assert r['exit_diff'] == 0 and r['entry_diff'] == 0


def test_initial_values_from_smaller_cap(par):
    """Starting values of a cap: states below the cap keep the previous solution's values."""
    prev = data.load_solution(4)
    V, x, chi = C.initial_values(5, par, prev)
    sp5, sp4 = C.state_space(5, par.K), prev.space
    small = sp5.n < 5
    j = sp4.index(sp5.s[small])
    occ = sp5.occupied[small]
    assert np.array_equal(V[small][occ], prev.V[j][occ])
    assert np.array_equal(chi[small][occ], prev.exit[j][occ])
