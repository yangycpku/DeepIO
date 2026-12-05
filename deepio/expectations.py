"""Expectations over successor states: exact sums and stratified-sampled sums (Section 2.4 of the paper, equation
(targets) and the paragraph after it; the row "Expectations" of the table of settings in the paper's appendix).

A successors function maps state vectors and the rivals' policies to the successor states and their weights,
    successors(own, s, x_lev, exit_lev, lam, par, Nbar) -> (own_next (B, L, 2), s_next (B, L, 2, K + 1), w (B, L)),
with the own outcome nu = 0, 1 on the last axis of own_next and s_next. `conventional.bellman` and
`conventional.entry_value` take one as their `successors` argument.

  exact     `conventional.successors`: every combination of the rivals' success counts (L = 4 x 2^(Nbar - 1)).
  sampled   R draws of the rivals' success counts, each combined with the four entry-by-shock branches, which are
            enumerated exactly (L = 4R). The weight of a successor is its branch probability
            divided by R, so every sum is an unbiased estimate of the exact one. The two own outcomes share the draws
            (the paper's table of settings: "common to both own outcomes and both values of the common shock").

The draws are stratified (the paragraph "Targets" after Algorithm 2): for each state vector and each quality level, the
R uniforms are u_r = (perm_r + v_r) / R with perm a random permutation of 0..R-1 and v_r uniform on [0, 1), so each u_r
is uniform and the R values cover the unit interval evenly. The success count on a level is the binomial inverse CDF at
u_r. perm="argsort" draws a uniformly random permutation (the plain version); perm="affine" draws the affine permutation
of the research code of the paper, (a r + c) mod R with a a random unit modulo R and c uniform, which has the same
marginal law of each u_r and the same stratification, and is an order of magnitude faster on CPUs.

Keys. A sampled successors function needs a random key. The deep learning method passes a successor factory, a
function key -> successors function: `Exact()` ignores the key; `Sampled(draws)` binds it,
`partial(sampled, key, draws=draws)`. Callers fold the block index into the key, so each block of state vectors
gets its own draws.
"""
import math
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import conventional as C

exact = C.successors


def stratified_uniforms(key, shape, R, dtype, perm="argsort"):
    """Stratified uniforms (*shape, R): for every index of `shape`, u_r = (perm_r + v_r) / R, r = 0..R-1, with perm
    a uniformly random permutation (argsort of R uniforms) or the affine permutation (a r + c) mod R, and
    v_r ~ U[0, 1)."""
    k1, k2, k3 = jax.random.split(key, 3)
    if perm == "affine":
        units = np.array([u for u in range(1, R) if math.gcd(u, R) == 1] or [1], np.int32)
        a = jnp.asarray(units)[jax.random.randint(k1, tuple(shape), 0, len(units))]
        c = jax.random.randint(k3, tuple(shape), 0, R)
        p = (a[..., None] * jnp.arange(R, dtype=jnp.int32) + c[..., None]) % R
    else:
        p = jnp.argsort(jax.random.uniform(k1, tuple(shape) + (R,), jnp.float32), axis=-1)
    v = jax.random.uniform(k2, tuple(shape) + (R,), dtype)
    return (p.astype(dtype) + v) / R


def binom_icdf(u, n, p, nmax):
    """Inverse CDF of Binomial(n, p) at u, elementwise: the smallest k with F(k) >= u, for n <= nmax (static).
    For p > 1/2 it returns n - icdf(1 - u; n, 1 - p), so the recursion pmf(k) = pmf(k - 1)
    (n - k + 1) / k q / (1 - q) runs with q <= 1/2; p = 0 gives 0 and p = 1 gives n."""
    dt = u.dtype
    n = jnp.asarray(n, jnp.int32)
    p = jnp.asarray(p, dt)
    flip = p > 0.5
    q = jnp.where(flip, 1.0 - p, p)
    v = jnp.where(flip, 1.0 - u, u)
    nf = n.astype(dt)
    r = q / (1.0 - q)
    pmf = (1.0 - q) ** nf
    F = pmf
    X = ((F < v) & (n > 0)).astype(jnp.int32)
    for k in range(1, nmax):                         # nmax <= Nbar is small: unrolled
        pmf = pmf * jnp.maximum(nf - k + 1.0, 0.0) / k * r
        F = F + pmf
        X = X + ((F < v) & (k < n)).astype(jnp.int32)
    return jnp.where(flip, n - X, X)


def sampled(key, own, s, x_lev, exit_lev, lam, par, Nbar, draws=64, stratify=True, perm="argsort"):
    """Sampled successors of the state vectors (own (B,), s (B, K + 1)) when the firm stays: the same triple as
    `conventional.successors` with L = 4 x draws. Rivals on level l exit if exit_lev[:, l], else invest x_lev[:, l];
    lam (B,) is the entry probability at the post-exit state that decides entry. The success counts of the staying
    rivals on each level are drawn by the inverse CDF at stratified uniforms; the entry and shock branches are
    enumerated. Weights are branch probability / draws, in the dtype of x_lev. stratify=False draws i.i.d.
    uniforms instead (for comparison only)."""
    K, R = par.K, int(draws)
    own = jnp.asarray(own, jnp.int32)
    s = jnp.asarray(s, jnp.int32)
    x_lev = jnp.asarray(x_lev)
    dt = x_lev.dtype
    B = s.shape[0]
    lv = jnp.arange(K + 1)
    stay = jnp.where(exit_lev, 0, s - (lv[None, :] == own[:, None]))              # rivals that stay, n_l
    rho = jnp.where(stay > 0, C.rho_of(jnp.where(stay > 0, x_lev, 0.0), par, jnp), 0.0).astype(dt)
    U = (stratified_uniforms(key, (B, K + 1), R, dt, perm) if stratify                   # per state vector and level
         else jax.random.uniform(key, (B, K + 1, R), dt))
    up = binom_icdf(jnp.moveaxis(U, -1, 1), stay[:, None, :], rho[:, None, :], max(Nbar - 1, 1))   # (B, R, K + 1)
    pre = jnp.zeros((B, R, K + 2), jnp.int32).at[..., :K + 1].add(stay[:, None, :] - up).at[..., 1:].add(up)
    room = stay.sum(1) + 1 < Nbar
    lam_eff = jnp.where(room, jnp.asarray(lam, dt), 0.0).astype(dt)
    one = jax.nn.one_hot
    w = jnp.full((B, R), 1.0 / R, dt)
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
            hs.append(jnp.stack(sn, axis=2))                                         # (B, R, 2, K + 1)
            os_.append(jnp.broadcast_to(jnp.clip(own[:, None] + jnp.arange(2) - zeta, 0, K)[:, None, :], (B, R, 2)))
            pz = par.delta if zeta else 1.0 - par.delta
            ws.append(w * (lam_eff if e else 1.0 - lam_eff)[:, None] * pz)
    return jnp.concatenate(os_, axis=1), jnp.concatenate(hs, axis=1), jnp.concatenate(ws, axis=1)


# ===================================================================================================== factories
@dataclass(frozen=True)
class Exact:
    """Successor factory of exact expectations: Exact()(key) is `conventional.successors` (the key is unused)."""

    def __call__(self, key):
        return C.successors

    def L(self, Nbar):
        """Successors per state vector."""
        return 4 * 2 ** max(Nbar - 1, 0)


@dataclass(frozen=True)
class Sampled:
    """Successor factory of sampled expectations with `draws` stratified draws (64 in the paper's table of settings) and
    the permutation `perm` of `stratified_uniforms`."""
    draws: int = 64
    perm: str = "argsort"

    def __call__(self, key):
        return partial(sampled, key, draws=self.draws, perm=self.perm)

    def L(self, Nbar):
        return 4 * self.draws
