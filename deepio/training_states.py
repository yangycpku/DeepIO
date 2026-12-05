"""Training states of the deep learning method (Algorithm 2, line 2) and simulated industries under NN policies.

Line 2 of Algorithm 2 advances the simulated industries a few periods and draws random states and their successors.
A new-states function holds the idea; `with_buffer` adds the bookkeeping:

    new_states(chains, sim_step, key, rng) -> (chains, new)

`chains` (n_chains, K + 1) int32 are the current industries, `sim_step(s, key)` moves states one period under the NNs
of the iteration, `rng` is a NumPy Generator owned by the run. The function returns the advanced industries and the
iteration's new states (n_new, K + 1) int32. Two are provided:
  `table_states`  with a table of profits: half the new states from the industries, advanced `adv`
                  periods; a quarter random states, half uniform over the industry states and half clustered
                  (`explore`); a quarter one-step successors of the random states;
  `game_states`   without a table: the same shares, with the random states
                  half perturbed industry states (`perturb`) and half clustered draws.

`with_buffer(new_states, cs, Nbar, par)` returns the states function the loop calls,
states_fn(aux, sim_step, key) -> (aux, train, n, chains): it starts the industries with one firm on the entry level
and a burn-in of `burn` periods at the first call, keeps each new state once, adds them to a buffer of unique states
with random eviction beyond `buffer`, fits the new states and a random subset of the buffer up to
`fitted` states, and pads the training states to a fixed shape. `every_state` returns every industry state of the
table instead. `after_fit` advances the industries `adv_after` periods under the new NNs after the fit, as the
paper's designs with a table do; the probe reads them there.

`simulate` runs industries for many periods under NN policies with `jax.lax.scan` (mu-hat and the firm counts of
notebook 04), with no table of states.
"""
import math
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .states import state_space


@dataclass(frozen=True)
class SampledStates:
    """Knobs of the training states (the row "Training states per iteration" of the paper's table of settings and its
    paragraph "Designs with a table of profits")."""
    n_new: int = 8192            # new states per iteration
    frac_sim: float = 0.5        # share from the simulated industries
    frac_random: float = 0.25    # share of random states; the rest: their one-step successors
    n_chains: int = 1024         # simulated industries, never restarted
    adv: int = 4                 # periods the industries advance before the fit (under the NNs of the iteration)
    adv_after: int = 4           # periods they advance after the fit, under the new NNs (0 without a table)
    burn: int = 20               # periods before their first use
    buffer: int = 65536          # unique states kept, random eviction beyond this
    fitted: int = 16384          # states fitted per iteration: the new ones and others from the buffer
    random: str = "explore"      # random states: "explore" (with a table) or "perturb" (half perturbed, without one)

    def __post_init__(self):
        if self.random not in ("explore", "perturb"):
            raise ValueError(f"random must be 'explore' or 'perturb', not {self.random!r}")


# ===================================================================================================== random states
def explore(rng, n, Nbar, K, frac_uniform=0.5):
    """The random states of the research code of the paper, n states (n, K + 1) int32. A share frac_uniform is uniform
    over the industry states (the number of firms m drawn with probability proportional to C(m + K - 1, m), then a
    uniform multiset of m levels); the rest has m uniform on 1..Nbar and levels uniform on 1..K (1/3) or clustered
    around a uniform center with a spread drawn from {1, 2, 4, 8} (2/3)."""
    nf = rng.integers(1, Nbar + 1, n)
    center = rng.uniform(1, K, n)[:, None]
    spread = rng.choice(np.array([1.0, 2.0, 4.0, 8.0]), n)[:, None]
    R_clu = np.clip(np.rint(center + spread * rng.standard_normal((n, Nbar))), 1, K)
    R_uni = rng.integers(1, K + 1, (n, Nbar))
    R = np.where((rng.uniform(size=n) < 1 / 3)[:, None], R_uni, R_clu).astype(np.int64)
    nu = int(round(frac_uniform * n))
    if nu:
        cnt = np.array([math.comb(m + K - 1, m) for m in range(1, Nbar + 1)], float)
        nf[:nu] = rng.choice(np.arange(1, Nbar + 1), nu, p=cnt / cnt.sum())
        u = rng.random((nu, Nbar + K - 1))
        for i in range(nu):
            m = nf[i]
            pos = np.sort(np.argsort(u[i, :m + K - 1])[:m])
            R[i, :m] = pos - np.arange(m) + 1
    mask = np.arange(Nbar)[None, :] < nf[:, None]
    H = np.zeros((n, K + 1), np.int32)
    np.add.at(H, (np.repeat(np.arange(n), Nbar), R.ravel()), mask.ravel().astype(np.int32))
    H[:, 0] = 0
    return H


def perturb(rng, H, n, Nbar, K):
    """n states near the states H: copies of rows of H with 1-3 firms moved by
    +-{1, 2, 3, 5} levels, 1-2 firms added, 1-2 firms removed, or every firm shifted by +-1 to 3 levels (a quarter
    each); levels stay in 1..K and the number of firms at most Nbar."""
    H = np.asarray(H)
    base = H[rng.integers(0, len(H), n)]
    out = np.zeros((n, K + 1), np.int32)
    ops = rng.integers(0, 4, n)
    for i in range(n):
        lv = np.repeat(np.arange(K + 1), base[i])
        op = ops[i]
        if op == 0 and len(lv):
            k = min(len(lv), int(rng.integers(1, 4)))
            idx = rng.choice(len(lv), k, replace=False)
            lv[idx] = np.clip(lv[idx] + rng.choice([-5, -3, -2, -1, 1, 2, 3, 5], k), 1, K)
        elif op == 1:
            lv = np.concatenate([lv, rng.integers(1, K + 1, int(rng.integers(1, 3)))])[:Nbar]
        elif op == 2 and len(lv) > 1:
            j = min(len(lv) - 1, int(rng.integers(1, 3)))
            lv = np.delete(lv, rng.choice(len(lv), j, replace=False))
        elif len(lv):
            lv = np.clip(lv + rng.choice([-3, -2, -1, 1, 2, 3]), 1, K)
        else:
            lv = rng.integers(1, K + 1, 1)
        out[i] = np.bincount(lv, minlength=K + 1)[:K + 1]
    out[:, 0] = 0
    return out


# ===================================================================================================== industries
def start(n, par):
    """n industries with one firm on the entry level."""
    s = np.zeros((n, par.K + 1), np.int32)
    s[:, par.omega_e] = 1
    return s


def advance(chains, sim_step, key, periods):
    """The industries `periods` periods on; returns (chains, the states after each period stacked)."""
    seen = []
    for k in jax.random.split(key, periods):
        chains = np.asarray(sim_step(chains, k), np.int32)
        seen.append(chains)
    return chains, (np.concatenate(seen) if seen else chains)


def _shares(cs):
    n_sim = int(round(cs.frac_sim * cs.n_new))
    n_rand = int(round(cs.frac_random * cs.n_new))
    n_succ = cs.n_new - n_sim - n_rand
    if n_succ > n_rand:
        raise ValueError("the successors' share may not exceed the random states' share")
    return n_sim, n_rand, n_succ


def table_states(cs, Nbar, par):
    """new_states with a table of profits."""
    n_sim, n_rand, n_succ = _shares(cs)

    def new_states(chains, sim_step, key, rng):
        k_adv, k_succ = jax.random.split(key)
        chains, seen = advance(chains, sim_step, k_adv, cs.adv)              # the industries move on
        sim = seen[rng.integers(0, len(seen), n_sim)]                         # states they visit
        rand = explore(rng, n_rand, Nbar, par.K)                              # random states
        succ = np.asarray(sim_step(rand[:n_succ], k_succ), np.int32)          # and their successors
        return chains, np.concatenate([sim, rand, succ])
    return new_states


def game_states(cs, Nbar, par):
    """new_states without a table: half the random states perturb the current
    industries, half are clustered draws (`explore` without its uniform part)."""
    n_sim, n_rand, n_succ = _shares(cs)
    n_pert = int(round(0.5 * n_rand))

    def new_states(chains, sim_step, key, rng):
        k_adv, k_succ = jax.random.split(key)
        chains, seen = advance(chains, sim_step, k_adv, cs.adv)
        sim = seen[rng.integers(0, len(seen), n_sim)]
        rand = np.concatenate([perturb(rng, chains, n_pert, Nbar, par.K),
                               explore(rng, n_rand - n_pert, Nbar, par.K, frac_uniform=0.0)])
        succ = np.asarray(sim_step(rand[:n_succ], k_succ), np.int32)
        return chains, np.concatenate([sim, rand, succ])
    return new_states


def _rng(key):
    return np.random.default_rng(int(jax.random.randint(key, (), 0, 2 ** 31 - 1)))


def with_buffer(new_states, cs, Nbar, par):
    """states_fn(aux, sim_step, key) -> (aux, train, n, chains) around new_states: the industries' start and burn-in,
    unique states, the buffer, the fitted subset and padding to `fitted` rows. aux holds the NumPy
    Generator (seeded from the first key), the industries and the buffer."""
    pad_to = max(cs.fitted, cs.n_new)

    def states_fn(aux, sim_step, key):
        k_burn, k_new, k_np = jax.random.split(key, 3)
        aux = dict(rng=_rng(k_np), chains=None, buffer=None) if aux is None else dict(aux)
        rng = aux["rng"]
        chains = aux["chains"]
        if chains is None:
            chains, _ = advance(start(cs.n_chains, par), sim_step, k_burn, cs.burn)
        chains, new = new_states(chains, sim_step, k_new, rng)
        new = np.unique(np.asarray(new, np.int32), axis=0)
        buf = aux["buffer"]
        if buf is None or cs.buffer <= 0:
            buf = new
        else:                     # this iteration's states first, then the older ones, each state once
            both = np.concatenate([new, buf])
            _, first = np.unique(both, axis=0, return_index=True)
            old = np.setdiff1d(first, np.arange(len(new)), assume_unique=True)
            if len(new) + len(old) > cs.buffer:
                old = rng.choice(old, max(0, cs.buffer - len(new)), replace=False)
            buf = np.concatenate([new, both[np.sort(old)]])
        train = buf
        if 0 < cs.fitted < len(buf):
            rest = np.arange(len(new), len(buf))
            k = min(max(0, cs.fitted - len(new)), len(rest))
            train = np.concatenate([new, buf[np.sort(rng.choice(rest, k, replace=False))]])
        train = train[:pad_to]
        n = len(train)
        train = np.concatenate([train, np.repeat(train[:1], pad_to - n, 0)]).astype(np.int32)
        aux.update(chains=chains, buffer=buf)
        return aux, train, n, chains
    states_fn.fixed = False
    return states_fn


def every_state(Nbar, par):
    """states_fn of the design that trains every industry state of the table, every iteration. The
    industries exist for the monitored states only and move in `after_fit`."""
    s = state_space(Nbar, par.K).s.astype(np.int32)

    def states_fn(aux, sim_step, key):
        aux = dict(rng=_rng(key), chains=None, buffer=None) if aux is None else aux
        return aux, s, len(s), aux["chains"]
    states_fn.fixed = True
    return states_fn


def after_fit(aux, sim_step, key, cs, par):
    """The industries `adv_after` periods on under the new NNs; at the first call they start
    with one firm on the entry level and a burn-in of `burn` periods. Returns aux."""
    if cs.adv_after <= 0:
        return aux
    aux = dict(aux)
    k_burn, k_adv = jax.random.split(key)
    chains = aux["chains"]
    if chains is None:
        chains, _ = advance(start(cs.n_chains, par), sim_step, k_burn, cs.burn)
    aux["chains"], _ = advance(chains, sim_step, k_adv, cs.adv_after)
    return aux


# ===================================================================================================== simulation
@partial(jax.jit, static_argnames=("setup", "nsteps"))
def _run(params, s, key, profit_fn, setup, nsteps):
    from . import dl
    W_fn = setup.W_fn(params)

    def body(s, k):
        def blk(sb, kb):
            k1, k2 = jax.random.split(kb)
            return dl.step(W_fn, sb, k2, profit_fn, setup.par, setup.Nbar, successors=setup.successors_fn(k1))
        nxt = dl._blocked(blk, (s,), setup.block(), k)
        return nxt, s.astype(jnp.int8)
    with jax.default_matmul_precision("highest"):
        return jax.lax.scan(body, s, jax.random.split(key, nsteps))


def simulate(params, s0, periods, key, profit_fn, setup, burn=0, keep_every=1, block=500):
    """Industries from s0 (B, K + 1) under the NN policies of `params` (the decisions of `dl.decisions`, entry with the
    setup's draws), with no table of states: `burn` periods, then `periods` periods in jitted `lax.scan` blocks of at
    most `block` periods. Returns dict(last (B, K + 1) int32, states (periods // keep_every, B, K + 1) int8, the
    states at the start of every keep_every-th period, and firms (periods, B), the number of firms at the start of
    each period)."""
    from . import dl
    profit_fn = dl.as_pytree(profit_fn)
    s = jnp.asarray(s0, jnp.int32)
    kb, kr = jax.random.split(key)
    for i, n in enumerate(_blocks(burn, block)):
        s, _ = _run(params, s, jax.random.fold_in(kb, i), profit_fn, setup, n)
    kept, firms, t = [], [], 0
    for i, n in enumerate(_blocks(periods, block)):
        s, rec = _run(params, s, jax.random.fold_in(kr, i), profit_fn, setup, n)
        rec = np.asarray(rec)
        firms.append(rec[:, :, 1:].sum(-1).astype(np.int16))
        idx = np.arange(n)[(np.arange(t, t + n) % keep_every) == 0]
        kept.append(rec[idx])
        t += n
    K1 = int(np.shape(s0)[1])
    return dict(last=np.asarray(s, np.int32),
                states=np.concatenate(kept) if kept else np.zeros((0, len(s0), K1), np.int8),
                firms=np.concatenate(firms) if firms else np.zeros((0, len(s0)), np.int16))


def _blocks(n, block):
    out = [block] * (n // block)
    if n % block:
        out.append(n % block)
    return out
