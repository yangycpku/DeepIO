"""Sampled expectations against exact ones, and the binomial inverse CDF."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from deepio import accuracy, conventional as C, data, dl, expectations as E


def test_binom_icdf_matches_scipy():
    rng = np.random.default_rng(0)
    u = rng.random(4000)
    n = rng.integers(0, 6, 4000)
    p = rng.choice([0.0, 0.1, 0.37, 0.5, 0.8, 1.0], 4000)
    k = np.asarray(E.binom_icdf(jnp.asarray(u), jnp.asarray(n), jnp.asarray(p), 6))
    ref = stats.binom.ppf(u, n, p)
    ref = np.where(p == 0, 0, np.where(p == 1, n, ref))
    assert np.array_equal(k, ref.astype(int))


@pytest.mark.parametrize("perm", ["argsort", "affine"])
def test_stratified_uniforms_cover_each_stratum(perm):
    U = np.asarray(E.stratified_uniforms(jax.random.PRNGKey(1), (50, 3), 16, jnp.float64, perm))
    assert U.shape == (50, 3, 16) and U.min() >= 0 and U.max() < 1
    assert np.all(np.sort(np.floor(U * 16), axis=-1) == np.arange(16))


@pytest.fixture(scope="module")
def nbar6():
    sol = data.load_solution(6)
    return sol, accuracy.firm_periods(sol)


def sampled_draws(nbar6, kinds, n_keys, n_rows=256):
    """W(0), W(1) and V^e (n_rows, 3) at n_rows state vectors from mu* and n_rows post-exit states at Nbar = 6 with the
    exact decisions: the exact sums and n_keys sampled sums per kind (float64)."""
    sol, mu = nbar6
    par, sp, Nbar = sol.par, sol.space, 6
    rng = np.random.default_rng(0)
    p = mu.ravel() / mu.sum()
    pick = rng.choice(p.size, n_rows, replace=True, p=p)
    st, own = np.unravel_index(pick, mu.shape)
    s = sp.s[st].astype(np.int32)
    dec = accuracy.decisions_from_table(sol, s)
    vf = C.table_value_fn(sol.V, Nbar, par.K)
    prof = dl.profit_from_table(Nbar, par, jnp.float64)
    rows = jnp.arange(n_rows, dtype=jnp.int32)
    # post-exit states with room for the entrant's value, drawn from the periods of the exact industry
    pp = accuracy.period_weights(mu, sp)
    j = sp.index(np.where(sol.exit, 0, sp.s.astype(np.int64)))
    p_post = np.bincount(j, weights=pp, minlength=sp.S) * (sp.n < Nbar)
    post = sp.s[rng.choice(sp.S, n_rows, p=p_post / p_post.sum())].astype(np.int32)
    x_post = np.where(sol.exit, 0.0, np.nan_to_num(sol.x))[sp.index(post)]

    @partial(jax.jit, static_argnames=("kind",))
    def run(key, kind):
        succ = {"exact": C.successors, "strat": partial(E.sampled, key, draws=64),
                "affine": partial(E.sampled, key, draws=64, perm="affine"),
                "iid": partial(E.sampled, key, draws=64, stratify=False)}[kind]
        W0, W1 = dl.targets(vf, dec, jnp.asarray(s), jnp.asarray(own, jnp.int32), rows, prof, par, Nbar,
                            successors=succ)
        Ve = C.entry_value(vf, jnp.asarray(post), jnp.asarray(x_post), par, Nbar, successors=succ)
        return jnp.stack([W0, W1, Ve], 1)
    exact = np.asarray(run(jax.random.PRNGKey(0), "exact"))
    return exact, {k: np.stack([np.asarray(run(jax.random.PRNGKey(100 + i), k)) for i in range(n_keys)])
                   for k in kinds}


def zscores(D, exact):
    m, sd = D.mean(0), D.std(0, ddof=1)
    zero = sd == 0
    assert np.all(np.abs(m - exact)[zero] <= 1e-9 * np.abs(exact)[zero])
    return (m - exact) / np.maximum(sd / np.sqrt(len(D)), 1e-9 * np.abs(exact) + 1e-12)


def test_sampled_expectations_unbiased(nbar6):
    """At 256 state vectors drawn from mu* at Nbar = 6 with the exact decisions, the mean over 100 keys of the
    sampled W(0), W(1) (64 stratified draws) and of the sampled entrant's value equals the exact sum: every z-score
    (mean - exact) / max(sd / 10, 1e-9 |exact| + 1e-12) is below 4.5 in absolute value (768 z-scores, float64), and
    the stratified draws have a smaller sd than i.i.d. draws on average."""
    exact, draws = sampled_draws(nbar6, ("strat", "iid"), 100)
    z = zscores(draws["strat"], exact)
    print(f"max |z| {np.max(np.abs(z)):.2f} over {z.size} z-scores; mean sd {draws['strat'].std(0).mean():.3e} "
          f"(i.i.d. {draws['iid'].std(0).mean():.3e})")
    assert z.size == 768 and np.max(np.abs(z)) < 4.5, np.max(np.abs(z))
    assert draws["strat"].std(0).mean() < draws["iid"].std(0).mean()


@pytest.mark.slow
def test_affine_permutation_unbiased(nbar6):
    """The affine permutation of the research code (perm="affine") as in the test above, with 1,000 keys: max |z| < 4.5
    and a smaller sd than i.i.d. draws. With 100 keys the sd of its estimates is underestimated at some state vectors
    (the affine family has 32 x 64 permutations, so the estimate across keys has heavier tails: max |z| 7.5 at 100 keys,
    2.4 at 1,000)."""
    exact, draws = sampled_draws(nbar6, ("affine", "strat", "iid"), 1000)
    for kind in ("affine", "strat"):
        z = zscores(draws[kind], exact)
        print(f"{kind}: max |z| {np.max(np.abs(z)):.2f}, mean sd {draws[kind].std(0).mean():.3e}, 99.9th percentile "
              f"of |sampled - exact| / sd {np.quantile(np.abs(draws[kind] - exact) / np.maximum(draws[kind].std(0), 1e-12), 0.999):.2f}")
        assert np.max(np.abs(z)) < 4.5
        assert draws[kind].std(0).mean() < draws["iid"].std(0).mean()
