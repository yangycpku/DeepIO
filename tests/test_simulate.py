"""Simulated industries from the shipped exact MPE against the research moments."""
import numpy as np

from deepio import checks, data, simulate


def test_shares_nbar4(exact4):
    """Percent of periods with n firms (10 paths x 10,000 periods): z-scores against the research simulation below
    checks.TOL_Z, and every mean inside the research range over 10 paths."""
    sim = simulate.simulate(exact4, seed=0)
    sm = simulate.summarize(sim)
    ref = data.load_moments()['exact_M5']['4']
    zmax, _ = checks.shares_zscore(sim, ref)
    assert zmax <= checks.TOL_Z
    outside, rows = checks.shares_in_range(sm, ref)
    assert outside == 0
    for k in ('entry_or_exit', 'invest_mean'):
        assert ref[k]['min'] <= sm[k]['mean'] <= ref[k]['max'], k


def test_shares_nbar6():
    """The same at the paper's cap Nbar = 6 (notebook 00 checks the z-scores only in its full run), with every rate
    of entry and exit and the investment per period inside the research range over 10 paths."""
    sim = simulate.simulate(data.load_solution(6), seed=0)
    sm = simulate.summarize(sim)
    ref = data.load_moments()['exact_M5']['6']
    zmax, _ = checks.shares_zscore(sim, ref)
    assert zmax <= checks.TOL_Z
    outside, _ = checks.shares_in_range(sm, ref)
    assert outside == 0
    for k in ('entry_and_exit', 'entry_only', 'exit_only', 'entry_or_exit', 'invest_mean'):
        assert ref[k]['min'] <= sm[k]['mean'] <= ref[k]['max'], k


def test_reproducible(exact4):
    a = simulate.simulate(exact4, T=500, paths=3, seed=7)
    b = simulate.simulate(exact4, T=500, paths=3, seed=7)
    assert np.array_equal(a['firms_pct'], b['firms_pct'])


def test_coupled_paths_are_stable(exact4):
    """T11: with coupled random numbers (`coupled=True`), raising every investment by a factor 1 + 1e-6 leaves all 10
    paths of 1,000 burn-in and 10,000 recorded periods identical (the comparison of mu-hat with mu* rests on this)."""
    a = simulate.simulate(exact4, burn=1000, record_states=True, coupled=True, seed=0)
    pert = data.load_solution(4)
    pert.x = pert.x * (1.0 + 1e-6)
    b = simulate.simulate(pert, burn=1000, record_states=True, coupled=True, seed=0)
    assert a["states"].shape == (10000, 10, exact4.par.K + 1)
    assert np.array_equal(a["states"], b["states"])
    assert not np.array_equal(a["invest_mean"], b["invest_mean"])
