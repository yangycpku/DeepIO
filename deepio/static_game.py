"""The product market: logit demand and Bertrand-Nash prices at an industry state (Section 2.1 of the paper).

Each of M consumers buys one product or the outside good. A product on level omega gives the utility
g(omega) - p + epsilon with type-I extreme value epsilon, so the firm's logit share is
    sigma_omega(p) = e^{g(omega) - p_omega} / (1 + sum_j e^{g(omega_j) - p_j}).
With marginal cost mc, the Bertrand-Nash prices solve the first-order conditions, equation (foc) of the paper,
    p_omega - mc = 1 / (1 - sigma_omega(p)),
and a firm on level omega earns the profit of equation (profit), pi(omega, s) = M sigma_omega(p) (p_omega - mc).

Firms on one level are symmetric and charge one price, so we solve the game in counts form: one markup m_omega =
p_omega - mc per level, with the level's count s_omega as the weight in the denominator of the shares. Following the
package of Pakes, Gowrisankaran and McGuire (and the research code), each of the Nbar - n(s) empty slots is priced as
a product on level 0 (quality -7, the "phantom" products): these products set their own Nash prices and take a small
share, but earn nothing that enters the model. Profits are those at the state before exit (Appendix B.2).

Solver: the fixed point m_omega <- 1 + sigma_omega(m) m_omega of Morrow and Skerlos (2011), whose map has zero own
derivative at the root, from m = 1, until no markup changes by more than PRICE_TOL; then three Newton steps on the
first-order conditions. The prices are unique (Caplin and Nalebuff 1991).

Without a table of profits the deep learning method solves the game at each state where it needs a profit:
`profit_jax` is the JAX version of the research code of the paper, 40 fixed-point iterations from m = 1, then 6
Newton steps whose Jacobian J = diag(1 - sigma + m sigma) - (m sigma)(c sigma)^T is inverted by Sherman-Morrison.
`GameProfit` wraps it as a pytree that jitted functions take as an argument.
"""
import math
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import params as P
from .states import state_space


def quality(levels, par):
    """Quality q = 3 omega - 7 of level omega (PGM93 numbering)."""
    return par.q_scale * np.asarray(levels, dtype=np.float64) + par.q_shift


def exp_g(q, wstar):
    """e^{g(q)}: e^q up to the kink w*, e^{w*} (2 - e^{w* - q}) above it, so that g is bounded (PM94 p. 572)."""
    q = np.asarray(q, dtype=np.float64)
    return np.where(q <= wstar, np.exp(np.minimum(q, wstar)), np.exp(wstar) * (2.0 - np.exp(wstar - q)))


def nash_markups(s, Nbar, par):
    """Bertrand-Nash markups m = p - mc and shares, one per level, at industry states s (B, K + 1).

    Returns (m, sigma), both (B, K + 1). Column 0 is a phantom product on level 0 (if par.phantom); columns of
    levels without a product hold m = 1 and sigma = 0."""
    s = np.asarray(s, dtype=np.float64)
    weight = s.copy()
    weight[:, 0] = (Nbar - s[:, 1:].sum(1)) if par.phantom else 0.0
    c = exp_g(quality(np.arange(s.shape[1]), par), par.wstar)[None, :] * np.exp(-par.mc)   # e^{g - mc}
    c = np.where(weight > 0, c, 0.0)          # products exist only on occupied levels (and level 0 if phantom)
    m = np.ones_like(weight)
    for _ in range(P.PRICE_MAXIT):
        e = c * np.exp(-m)
        sigma = e / (1.0 + (weight * e).sum(1, keepdims=True))
        m_new = 1.0 + sigma * m
        done = np.max(np.abs(m_new - m)) < P.PRICE_TOL
        m = m_new
        if done:
            break
    L = s.shape[1]
    diag = np.arange(L)
    for _ in range(3):                                           # Newton on F(m) = 1 - m (1 - sigma(m)) = 0
        e = c * np.exp(-m)
        sigma = e / (1.0 + (weight * e).sum(1, keepdims=True))
        F = 1.0 - m * (1.0 - sigma)
        # dsigma_l / dm_k = -sigma_l 1{l = k} + sigma_l sigma_k weight_k
        J = m[:, :, None] * sigma[:, :, None] * (sigma * weight)[:, None, :]
        J[:, diag, diag] += -(1.0 - sigma) - m * sigma
        m = m - np.linalg.solve(J, F[:, :, None])[:, :, 0]
    e = c * np.exp(-m)
    sigma = e / (1.0 + (weight * e).sum(1, keepdims=True))
    foc = np.abs(1.0 - m * (1.0 - sigma))
    assert foc.max() < 1e-9, f"price game did not converge: FOC residual {foc.max()}"
    return m, sigma


def profit_table(Nbar, par, chunk=100_000):
    """pi(omega, s) at every industry state with at most Nbar firms: an (S, K + 1) table, NaN where s_omega = 0."""
    sp = state_space(Nbar, par.K)
    out = sp.empty_table()
    for a in range(0, sp.S, chunk):
        s = sp.s[a:a + chunk]
        m, sigma = nash_markups(s, Nbar, par)
        out[a:a + chunk] = np.where(s > 0, par.M * sigma * m, np.nan)
    out[:, 0] = np.nan
    return out


def monopoly_profit(Nbar, par):
    """The profit of one firm on level K with Nbar - 1 phantom products, the largest profit at cap Nbar: the value
    bound of the design without a table is this over (1 - beta)."""
    s = np.zeros((1, par.K + 1))
    s[0, par.K] = 1
    m, sigma = nash_markups(s, Nbar, par)
    return float(par.M * sigma[0, par.K] * m[0, par.K])


# ===================================================================================================== JAX
def profit_jax(own, s, Nbar, par, dtype=jnp.float32, zeta=40, newton=6):
    """pi(own, s) at state vectors (own (...), s (..., K + 1)), in `dtype`: the markup fixed point m <- 1 + sigma(m) m
    from m = 1 for `zeta` iterations, then `newton` Newton steps on F = m (1 - sigma) - 1 with the Jacobian
    diag(g) - (m sigma)(c sigma)^T, g = 1 - sigma + m sigma, inverted by Sherman-Morrison.
    c holds the counts, with the Nbar - n(s) phantom products on level 0 (if par.phantom)."""
    K = par.K
    c = jnp.asarray(s, jnp.int32).astype(dtype)
    n = c[..., 1:].sum(-1)
    c = c.at[..., 0].set(jnp.maximum(Nbar - n, 0.0) if par.phantom else 0.0)
    q = par.q_scale * jnp.arange(K + 1, dtype=dtype) + par.q_shift
    w = par.wstar
    a = jnp.where(q <= w, jnp.exp(jnp.minimum(q, w)), math.exp(w) * (2.0 - jnp.exp(w - q))) * math.exp(-par.mc)

    def sigma(m):
        e = a * jnp.exp(-m)
        return e / (1.0 + (c * e).sum(-1, keepdims=True))
    m = jax.lax.fori_loop(0, zeta, lambda i, m: 1.0 + sigma(m) * m, jnp.ones(c.shape, dtype))
    for _ in range(newton):
        sg = sigma(m)
        F = m * (1.0 - sg) - 1.0
        g = 1.0 - sg + m * sg
        GF, Ga, b = F / g, m * sg / g, c * sg
        m = m - (GF + Ga * (b * GF).sum(-1, keepdims=True) / (1.0 - (b * Ga).sum(-1, keepdims=True)))
    pi = jnp.where(c > 0, par.M * m * sigma(m), 0.0)
    return jnp.take_along_axis(pi, jnp.asarray(own, jnp.int32)[..., None], axis=-1)[..., 0]


@partial(jax.tree_util.register_dataclass, data_fields=[], meta_fields=["Nbar", "par", "dtype"])
@dataclass(frozen=True)
class GameProfit:
    """profit_fn(own, s) -> pi from the price game at each state (`profit_jax`), with no table of profits."""
    Nbar: int
    par: P.Params
    dtype: object = jnp.float32

    def __call__(self, own, s):
        return profit_jax(own, s, self.Nbar, self.par, self.dtype)
