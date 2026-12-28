"""The deep learning method: Algorithm 2 of the paper (Section 2.4; settings in Appendix "Settings of the Deep Learning
Method" and its table of settings), for the quality ladder model of `params.py`.

Algorithm 2, line by line (the printed numbers), and where each line lives here:
  input  value NNs at Phi^0, where W-hat^0 = phi and Delta W-hat = 0              `nn.init` (zero output layers)
  2      advance the industries; random states and successors                    `training_states`
  3      x-hat, chi-hat, lambda-hat at these states from Phi^j; hold them fixed   `decisions_at`
  4      targets W^j(0), W^j(1), equation (targets)                               `targets_at` (`conventional.bellman`)
  5      gradient steps on equation (fit) from Phi^j                              `fit`
  6      optionally, the guard                                                    `guard`
  7      stop when the training residual stops falling at the smallest rate       `residual`, `plateau`, `floor_plateau`
`iterate` runs one pass of lines 2-7 in this order, and `solve` repeats it until the stop, then runs the polish.

Two designs, as in the paper (`Config`, built by `profit_table_design` and `price_game_design`):
  * With a table of profits (M = 5): each fit runs `inner` constant-rate chunks from the peak to lr_floor; the peak,
    1e-3 at first, falls by 0.3 when the largest training residual at the monitored states (4,096 table states drawn
    once and the 1,024 simulated industries) has not fallen by 10 percent over 8 iterations; the run stops when this
    happens at lr_floor; then `polish` iterations with exit and entry from a frozen copy of the NNs and `unfreeze`
    ordinary ones (the appendix paragraph "Designs with a table of profits"). schedule = "staircase".
  * Without a table (M = 20): one rate per fit, 3e-3 until 60 iterations are done, then x 0.93 per iteration to
    lr_floor; the training residual (a count-weighted mean on 512 industry states and 256 perturbed states) every 5
    iterations; the probe set is frozen at the floor, and the run stops when 4 probes there do not improve on the
    reference by 5 percent; the guard is on (the paper's table of settings). schedule = "decay".

Policies (equations (Vhat), (x), (chi), (Ve), (lambda)). The NNs give W-hat^0 and Delta W-hat at a state vector
(`nn.continuation`); investment and the value follow in closed form (`closed_form`), and
    V-hat(omega, s) = max{phi, pi(omega, s) - x + beta (W-hat^0 + rho(x) Delta W-hat)}.
Three rules follow the research code rather than the equations as written:
  * Entry at the package post-exit state. Equation (W) takes the entry decision at s~^x, which counts the own firm
    as staying; the Pakes-Gowrisankaran-McGuire package and the research code take it at s^x, which leaves the own
    firm out when its rule is to exit (`conventional` docstring; Appendix "Accuracy Measures" of the paper).
  * Exit per level, chi = 1{v <= phi}, instead of the package's cascade (`conventional.exit_cascade`).
    The two agree where the values of staying increase in the level, as at the MPE.
  * x-hat = 0 where chi-hat = 1. In the entrant's value, incumbents whose rule at s^x is to exit stay put and invest
    nothing.

Functions, not parameters. Every function of the NN path takes a continuation function W_fn(own, s) -> (W0, dW):
`nn.continuation(params, scales)` builds it from NN parameters, `accuracy.table_continuation` from tables. A value
function value_fn(own, s) -> V-hat (`vhat_fn`) is what `conventional.bellman` takes. Computations run in the dtype of
the W values: float32 for the NNs, float64 for tables. Profits come as profit_fn(own, s) -> pi, a pytree passed to the
jitted functions as an argument: `TableProfit` with a table, `static_game.GameProfit` without one.

Expectations. A successor factory maps a random key to a successors function (`expectations.Exact()`,
`expectations.Sampled(draws)`). Every expectation is evaluated in blocks of at most `max_evals` NN evaluations
(2^20 by default), with the block index folded into the key. Shapes are fixed (min(Nbar, K) slots per state, padded rows,
fixed numbers of training and monitored states), so each jitted function compiles once; `TRACES` counts the traces.
"""
import collections
import functools
import math
import pickle
import time
from dataclasses import dataclass, field, replace
from functools import lru_cache, partial
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import conventional as C
from . import expectations as E
from . import nn
from . import params as P
from . import training_states as TS
from .states import rank, state_space
from .static_game import GameProfit, monopoly_profit, profit_table
from .training_states import SampledStates

TRACES = collections.Counter()       # traces of the jitted functions (the tests check that each compiles once)
MAX_EVALS = 2 ** 20                  # NN evaluations per block of an expectation
F32 = jnp.float32


def _highest(fn):
    """Trace `fn` with matmul precision "highest" (true float32 on GPUs, no TF32), as the research code sets it."""
    @functools.wraps(fn)
    def wrapped(*a, **k):
        with jax.default_matmul_precision("highest"):
            return fn(*a, **k)
    return wrapped


# ===================================================================================================== profits
@jax.tree_util.register_dataclass
@dataclass
class TableProfit:
    """pi(omega, s) read from a profit table (S, K + 1) by the index of s."""
    table: jax.Array
    T: jax.Array

    def __call__(self, own, s):
        return self.table[rank(jnp.asarray(s, jnp.int32), self.T, jnp), jnp.asarray(own, jnp.int32)]


@partial(jax.tree_util.register_dataclass, data_fields=[], meta_fields=["fn"])
@dataclass(frozen=True)
class StaticFn:
    """A plain function passed to a jitted function as a static argument."""
    fn: Callable

    def __call__(self, *a):
        return self.fn(*a)


def as_pytree(f):
    """f itself if it is a pytree (TableProfit, GameProfit), else StaticFn(f)."""
    if isinstance(f, (TableProfit, GameProfit, StaticFn)):
        return f
    leaves = jax.tree_util.tree_leaves(f)
    return StaticFn(f) if (len(leaves) == 1 and leaves[0] is f) else f


@lru_cache(maxsize=8)
def _profit_np(Nbar, par):
    return np.nan_to_num(profit_table(Nbar, par))            # 0 where no firm sits on a level


def profit_from_table(Nbar, par, dtype=F32):
    """profit_fn from `static_game.profit_table` at cap Nbar, in `dtype` (float32 for the NNs)."""
    return TableProfit(jnp.asarray(_profit_np(Nbar, par), dtype), jnp.asarray(state_space(Nbar, par.K).T))


def scales_from_table(Nbar, par):
    """nn.Scales with a table of profits: Vmax = max pi / (1 - beta) over the table, c0 = 20 and
    Nscale = 1 at every M (the appendix paragraph "Value NNs of the quality ladder model")."""
    return nn.Scales(phi=float(par.phi), Vmax=float(_profit_np(Nbar, par).max() / (1.0 - par.beta)), M=float(par.M),
                     c0=20.0, nscale=1.0)


def scales_from_game(Nbar, par):
    """nn.Scales without a table: Vmax = the profit of a monopolist on level K with Nbar - 1 phantom products over
    (1 - beta), c0 = 4 M (the same paragraph) and Nscale = max(1, Nbar / 6)."""
    return nn.Scales(phi=float(par.phi), Vmax=monopoly_profit(Nbar, par) / (1.0 - par.beta), M=float(par.M),
                     c0=4.0 * float(par.M), nscale=nn.nscale(Nbar))


# ===================================================================================================== policies
@jax.tree_util.register_dataclass
@dataclass
class Decisions:
    """The NN policies at a batch of states s (B, K + 1). Per level (B, K + 1): V = V-hat (phi in column 0, NaN where
    no firm), x = x-hat (0 where no firm or exit), exit = chi-hat, W0 = W-hat^0 and dW = Delta W-hat (NaN where no
    firm). s_post (B, K + 1) is the post-exit state; Ve (B,) the entrant's value at s_post (NaN where n(s_post) =
    Nbar) and entry (B,) the entry decision lambda-hat."""
    V: jax.Array
    x: jax.Array
    exit: jax.Array
    W0: jax.Array
    dW: jax.Array
    s_post: jax.Array
    Ve: jax.Array
    entry: jax.Array


def closed_form(W0, dW, profit, par):
    """Equations (x) and (Vhat) before the max with phi: x and rho from `conventional.gain_invest` (equation (x) with
    max{Delta W-hat, 0}), v = pi - x + beta (W0 + rho dW). Returns (v, x, rho)."""
    x, rho = C.gain_invest(dW, par, jnp)
    return profit - x + par.beta * (W0 + rho * dW), x, rho


def vhat_fn(W_fn, profit_fn, par, policy_W_fn=None):
    """value_fn(own, s) -> V-hat of equation (Vhat), with exit per level (the counterpart of
    `conventional.table_value_fn`). With policy_W_fn, stay or exit comes from policy_W_fn and the value and investment
    from W_fn (the polish)."""
    def value_fn(own, s):
        W0, dW = W_fn(own, s)
        prof = profit_fn(own, s).astype(W0.dtype)
        v, _, _ = closed_form(W0, dW, prof, par)
        if policy_W_fn is None:
            return jnp.where(v > par.phi, v, par.phi)
        P0, PdW = policy_W_fn(own, s)
        vp, _, _ = closed_form(P0.astype(W0.dtype), PdW.astype(W0.dtype), prof, par)
        return jnp.where(vp > par.phi, v, par.phi)
    return value_fn


def slots(s, Nbar):
    """The occupied levels of states s (B, K + 1), lowest first: lev (B, G) int32 and mask (B, G), G = min(Nbar, K).
    Unused slots repeat the first slot's level and are masked."""
    occ = s[:, 1:] > 0
    lev = (jnp.argsort(~occ, axis=1, stable=True)[:, :Nbar] + 1).astype(jnp.int32)
    mask = jnp.take_along_axis(occ, lev - 1, axis=1)
    return jnp.where(mask, lev, lev[:, :1]), mask


def _scatter(lev, mask, vals, fill, K1):
    B = lev.shape[0]
    out = jnp.full((B, K1), fill, vals.dtype)
    return out.at[jnp.arange(B)[:, None], jnp.where(mask, lev, K1)].set(vals, mode="drop")


def _closed_at(W_fn, s, profit_fn, par, Nbar):
    """W-hat, closed forms and per-level exit at the occupied-level slots of states s (`slots`)."""
    lev, mask = slots(s, Nbar)
    sb = jnp.broadcast_to(s[:, None, :], lev.shape + (s.shape[1],))
    W0, dW = W_fn(lev, sb)
    v, x, _ = closed_form(W0, dW, profit_fn(lev, sb).astype(W0.dtype), par)
    ex = mask & (v <= par.phi)
    return lev, mask, W0, dW, v, x, ex


def decisions(W_fn, states, profit_fn, par, Nbar, successors=C.successors):
    """x-hat, chi-hat and lambda-hat at states (B, K + 1) (Algorithm 2, line 3; equations (x), (chi), (Ve),
    (lambda)). Exit per level, chi = 1{v <= phi}; V-hat = phi and x-hat = 0 where chi = 1. The post-exit state drops
    every exiting firm. The entrant's value is `conventional.entry_value` at s_post, with the
    incumbents investing x-hat at s_post read as a current state and x-hat = 0 where their rule at s_post is to exit
    entry = 1{V^e >= phi^e} and n(s_post) < Nbar (equation (lambda))."""
    s = jnp.asarray(states, jnp.int32)
    K1 = s.shape[1]
    lev, mask, W0, dW, v, x, ex = _closed_at(W_fn, s, profit_fn, par, Nbar)
    dt = W0.dtype
    nan = jnp.asarray(jnp.nan, dt)
    V = _scatter(lev, mask, jnp.where(ex, par.phi, v), nan, K1).at[:, 0].set(par.phi)
    x_tab = _scatter(lev, mask, jnp.where(ex, 0.0, x).astype(dt), jnp.zeros((), dt), K1)
    exit_tab = _scatter(lev, mask, ex, False, K1)
    W0_tab = _scatter(lev, mask, W0, nan, K1)
    dW_tab = _scatter(lev, mask, dW, nan, K1)
    s_post = jnp.where(exit_tab, 0, s)
    Ve, entry = entry_at(W_fn, s_post, profit_fn, par, Nbar, successors)
    return Decisions(V=V, x=x_tab, exit=exit_tab, W0=W0_tab, dW=dW_tab, s_post=s_post, Ve=Ve, entry=entry)


def entry_at(W_fn, s_post, profit_fn, par, Nbar, successors=C.successors):
    """The entrant's value V^e and the entry decision lambda at states s_post (B, K + 1) read as post-exit states
    (equations (Ve), (lambda)): the incumbents of s_post invest x-hat at s_post read as a current state, 0 where
    their rule there is to exit; V^e = NaN and lambda = False where n(s_post) = Nbar."""
    s_post = jnp.asarray(s_post, jnp.int32)
    lev, mask, W0, _, _, x, ex = _closed_at(W_fn, s_post, profit_fn, par, Nbar)
    dt = W0.dtype
    x_post = _scatter(lev, mask, jnp.where(ex, 0.0, x).astype(dt), jnp.zeros((), dt), s_post.shape[1])
    room = s_post[:, 1:].sum(1) < Nbar
    s_e = jnp.where(room[:, None], s_post, 0)                 # a valid state where no entrant fits (masked below)
    Ve = C.entry_value(vhat_fn(W_fn, profit_fn, par), s_e, x_post, par, Nbar, successors=successors)
    return jnp.where(room, Ve, jnp.asarray(jnp.nan, dt)), room & (Ve >= par.phi_e)


# ===================================================================================================== blocks
def _blocked(fn, args, block, key):
    """fn(*args_block, key_block) over blocks of `block` leading entries (jax.lax.map), with the block index folded
    into the key; inputs are padded by repeating entry 0 and outputs cut back."""
    n = args[0].shape[0]
    block = max(1, min(int(block), n))
    nb = -(-n // block)
    pad = nb * block - n

    def prep(a):
        a = jnp.asarray(a)
        if pad:
            a = jnp.concatenate([a, jnp.broadcast_to(a[:1], (pad,) + a.shape[1:])], 0)
        return a.reshape((nb, block) + a.shape[1:])
    xs = tuple(prep(a) for a in args)
    out = jax.lax.map(lambda t: fn(*t[0], jax.random.fold_in(key, t[1])), (xs, jnp.arange(nb, dtype=jnp.int32)))
    return jax.tree_util.tree_map(lambda o: o.reshape((nb * block,) + o.shape[2:])[:n], out)


@dataclass(frozen=True)
class Setup:
    """The static part of a run, shared by the jitted functions: primitives, cap, scales, how W_fn is built from the
    parameters (`continuation`), the successor factory and the evaluation budget per block."""
    par: P.Params
    Nbar: int
    scales: nn.Scales
    continuation: Callable = nn.continuation
    successors_fn: Callable = E.Exact()
    max_evals: int = MAX_EVALS

    def L(self):
        f = getattr(self.successors_fn, "L", None)
        return f(self.Nbar) if f is not None else 4 * 2 ** max(self.Nbar - 1, 0)

    def block(self):
        """Rows per block: at most max_evals NN evaluations (L successors x 2 own outcomes per row)."""
        return max(1, self.max_evals // (2 * self.L()))

    def W_fn(self, params):
        return self.continuation(params, self.scales)


@partial(jax.jit, static_argnames=("setup",))
@_highest
def decisions_at(params, states, key, profit_fn, setup, policy_params=None):
    """`decisions` at states (B, K + 1) under the parameters, in blocks (jitted). With policy_params, exit and entry
    come from the frozen copy and investment from params (the polish)."""
    TRACES["decisions_at"] += 1
    W_fn = setup.W_fn(params)
    par, Nbar = setup.par, setup.Nbar

    def blk(st, k):
        d = decisions(W_fn, st, profit_fn, par, Nbar, successors=setup.successors_fn(k))
        if policy_params is None:
            return d
        df = decisions(setup.W_fn(policy_params), st, profit_fn, par, Nbar, successors=setup.successors_fn(k))
        return replace(d, exit=df.exit, entry=df.entry, Ve=df.Ve, s_post=df.s_post,
                       x=jnp.where(df.exit, 0.0, d.x).astype(d.x.dtype), V=jnp.where(df.exit, par.phi, d.V))
    return _blocked(blk, (jnp.asarray(states, jnp.int32),), setup.block(), key)


# ===================================================================================================== targets
def rows_of(states, Nbar):
    """Training rows (the paper's appendix: "one training state vector for each occupied level"): G = min(Nbar, K) slots
    per state (a state has at most Nbar firms on at most K levels), own (B G,) int32, state (B G,) int32 (the index into
    `states`) and valid (B G,) bool (NumPy)."""
    states = np.asarray(states)
    occ = states[:, 1:] > 0
    lev = np.argsort(~occ, axis=1, kind="stable")[:, :Nbar] + 1
    valid = np.take_along_axis(occ, lev - 1, axis=1)
    return (lev.ravel().astype(np.int32), np.repeat(np.arange(len(states)), lev.shape[1]).astype(np.int32),
            valid.ravel())


def bucket(R, block, fixed=False):
    """(cap, block) for R rows. fixed=True (the same rows every iteration): the least padding. Otherwise the cap
    grows by factors of 1.25 from 1,024, so that a varying row count compiles few shapes."""
    R = max(int(R), 1)
    if fixed:
        nb = -(-R // block)
        b = -(-(-(-R // nb)) // 64) * 64
        return nb * b, b
    cap = 1024
    while cap < R:
        cap = int(math.ceil(cap * 1.25 / 64)) * 64
    if cap <= block:
        return cap, cap
    return -(-cap // block) * block, block


def targets(value_fn, dec, states, own, state, profit_fn, par, Nbar, successors=C.successors):
    """W^j(0), W^j(1) of equation (targets) (Algorithm 2, line 4) at the rows (own, state): the right side of
    equation (W) with V-hat^j at the successors, `conventional.bellman` with the rivals' policies dec at the row's
    state. dec.entry is the decision at the package post-exit state."""
    s = jnp.asarray(states)[state]
    dt = dec.x.dtype
    out = C.bellman(value_fn, own, s, dec.x[state], dec.exit[state], dec.entry[state].astype(dt),
                    profit_fn(own, s).astype(dt), par, Nbar, successors=successors)
    return out["W0"], out["W1"]


@partial(jax.jit, static_argnames=("setup", "block"))
@_highest
def targets_at(params, dec, states, own, state, key, profit_fn, setup, block, policy_params=None):
    """`targets` at padded rows in blocks of `block` rows (jitted). With policy_params (the polish), stay or exit at
    the successors comes from the frozen copy and the values from params."""
    TRACES["targets_at"] += 1
    pol = None if policy_params is None else setup.W_fn(policy_params)
    value_fn = vhat_fn(setup.W_fn(params), profit_fn, setup.par, policy_W_fn=pol)

    def blk(o, i, k):
        return targets(value_fn, dec, states, o, i, profit_fn, setup.par, setup.Nbar, successors=setup.successors_fn(k))
    return _blocked(blk, (own, state), block, key)


@jax.tree_util.register_dataclass
@dataclass
class Batch:
    """Training rows padded to `cap`: inputs z (cap, 4K), raw targets t0, t1 and loss weights w0, w1 (cap,), all
    float32; the number n of valid rows (traced); the rows (own, state) and the targets W0t, dWt in their own dtype
    (for a fit of tables in the tests)."""
    z: jax.Array
    t0: jax.Array
    t1: jax.Array
    w0: jax.Array
    w1: jax.Array
    n: jax.Array
    own: jax.Array
    state: jax.Array
    W0t: jax.Array
    dWt: jax.Array

    def arrays(self):
        return dict(z=self.z, t0=self.t0, t1=self.t1, w0=self.w0, w1=self.w1)


@partial(jax.jit, static_argnames=("scales",))
def make_batch(states, own, state, W0t, W1t, scales, n):
    """The Batch of equation (fit): inputs at the rows, raw targets (`nn.to_raw`) and loss weights (`nn.loss_weights`)."""
    TRACES["make_batch"] += 1
    states = jnp.asarray(states, jnp.int32)
    K = states.shape[1] - 1
    dWt = W1t - W0t
    t0, t1 = nn.to_raw(W0t, dWt, scales)
    w0, w1 = nn.loss_weights(W0t, dWt, scales)
    return Batch(z=nn.encode(own, states[state], K, scales.nscale), t0=t0, t1=t1, w0=w0, w1=w1,
                 n=jnp.asarray(n, jnp.int32), own=own, state=state, W0t=W0t, dWt=dWt)


# ===================================================================================================== the fit
# Adam's moments (optax.adam's defaults); the step is params - lr * update. The decay rates are float32 scalars so that
# the bias correction is float32 whether or not JAX's float64 is on.
ADAM = optax.scale_by_adam(b1=np.float32(0.9), b2=np.float32(0.999))


def staircase(peak, cfg):
    """The learning rates of one fit: `inner` constant-rate chunks, geometric from the peak to lr_floor
    (the appendix paragraph "Designs with a table of profits"). inner = 1: the peak throughout."""
    if cfg.inner <= 1:
        return [float(peak)]
    lo = min(cfg.lr_floor, peak)
    return [float(peak * (lo / peak) ** (j / (cfg.inner - 1))) for j in range(cfg.inner)]


@partial(jax.jit, static_argnames=("nsteps", "batch_size"))
@_highest
def fit_chunk(params, opt_state, arrays, n, key, lr, nsteps, batch_size):
    """nsteps Adam steps at the rate lr on minibatches of batch_size rows drawn with replacement from the n valid
    rows. Returns (params, opt_state, losses (nsteps,))."""
    TRACES["fit_chunk"] += 1

    def step(carry, k):
        p, s = carry
        idx = jax.random.randint(k, (batch_size,), 0, n, dtype=jnp.int32)
        l, g = jax.value_and_grad(nn.loss)(p, {name: a[idx] for name, a in arrays.items()})
        u, s = ADAM.update(g, s, p)
        return (jax.tree_util.tree_map(lambda a, b: a - lr * b, p, u), s), l
    (params, opt_state), ls = jax.lax.scan(step, (params, opt_state), jax.random.split(key, nsteps))
    return params, opt_state, ls


def fit(params, opt_state, batch, peak, cfg, key):
    """Algorithm 2, line 5: `steps` Adam steps on equation (fit) from Phi^j, in `inner` constant-rate chunks from the
    peak to lr_floor (`staircase`), each one jitted lax.scan; the Adam moments carry over between iterations.
    Returns (params, opt_state, loss_last), loss_last the mean minibatch loss over the last tenth of the steps (the
    guard's loss)."""
    rates = staircase(peak, cfg)
    ns = max(1, cfg.steps // len(rates))
    losses = []
    for lr, k in zip(rates, jax.random.split(key, len(rates))):
        params, opt_state, ls = fit_chunk(params, opt_state, batch.arrays(), batch.n, k, jnp.asarray(lr, F32),
                                          nsteps=ns, batch_size=cfg.batch)
        losses.append(ls)
    ls = jnp.concatenate(losses)
    return params, opt_state, float(ls[-max(1, ls.shape[0] // 10):].mean())


# ===================================================================================================== one period
def step(W_fn, s, key, profit_fn, par, Nbar, successors=C.successors):
    """One period of industries s (B, K + 1) under the decisions of W_fn, with the timing of `simulate.step`: exit,
    entry at the post-exit state, the staying firms' successes, the common shock."""
    s = jnp.asarray(s, jnp.int32)
    K = par.K
    dec = decisions(W_fn, s, profit_fn, par, Nbar, successors=successors)
    dt = dec.x.dtype
    k1, k2 = jax.random.split(key)
    stay = dec.s_post
    rho = jnp.where(stay > 0, C.rho_of(jnp.where(stay > 0, dec.x, 0.0), par, jnp), 0.0).astype(dt)
    up = E.binom_icdf(jax.random.uniform(k1, stay.shape, dt), stay, rho, Nbar)
    zeta = jax.random.uniform(k2, (s.shape[0],), dt) < par.delta
    pre = jnp.zeros((s.shape[0], K + 2), jnp.int32).at[:, :K + 1].add(stay - up).at[:, 1:].add(up)
    pre = pre.at[:, par.omega_e].add(dec.entry.astype(jnp.int32))
    nxt = jnp.where(zeta[:, None], pre[:, 1:], pre[:, :K + 1].at[:, K].add(pre[:, K + 1]))
    return nxt.at[:, 0].set(0)


@partial(jax.jit, static_argnames=("setup",))
@_highest
def step_at(params, s, key, profit_fn, setup):
    """`step` under the parameters, in blocks (jitted)."""
    TRACES["step_at"] += 1
    W_fn = setup.W_fn(params)

    def blk(sb, k):
        k1, k2 = jax.random.split(k)
        return step(W_fn, sb, k2, profit_fn, setup.par, setup.Nbar, successors=setup.successors_fn(k1))
    return _blocked(blk, (jnp.asarray(s, jnp.int32),), setup.block(), key)


# ===================================================================================================== training residual
@partial(jax.jit, static_argnames=("par",))
def _stay(prof, W0, W1, par):
    v, _ = C.stay_value(prof, W1, W0, par, jnp)
    return jnp.maximum(v, par.phi)


@partial(jax.jit, static_argnames=("setup",))
def _profit_rows(profit_fn, own, states, state, setup):
    return profit_fn(own, states[state])


def bellman_rows(params, states, own, state, key, profit_fn, setup, replicas=1, entry_setup=None):
    """B V-hat and V-hat at rows (own, state) of states (B, K + 1): B V-hat is the right side of equation (bellman) when
    the rivals and the entrant follow the NN policies and the firm maximizes over its own investment and exit (Appendix
    "Accuracy Measures" of the paper). The entry decisions come from entry_setup's successors (default: setup's); the
    targets are the mean of `replicas` independent draws, and the noise is 0.5 |B_1 V-hat - B_2 V-hat| with two
    replicas. Computed in the dtype of the continuation. Returns dict(BV, V, noise, W0, W1) as float64 NumPy, W0 and W1
    the (mean) targets."""
    profit_fn = as_pytree(profit_fn)
    k0, k1 = jax.random.split(key)
    sj = jnp.asarray(states, jnp.int32)
    oj, ij = jnp.asarray(own, jnp.int32), jnp.asarray(state, jnp.int32)
    dec = decisions_at(params, sj, k0, profit_fn, entry_setup or setup)
    V = np.asarray(dec.V[ij, oj], float)
    prof = _profit_rows(profit_fn, oj, sj, ij, setup)
    Ws = [targets_at(params, dec, sj, oj, ij, jax.random.fold_in(k1, r), profit_fn, setup, setup.block())
          for r in range(replicas)]
    W0 = sum(w[0] for w in Ws) / replicas
    W1 = sum(w[1] for w in Ws) / replicas
    BV = np.asarray(_stay(prof.astype(W0.dtype), W0, W1, setup.par), float)
    noise = np.zeros_like(BV)
    if replicas == 2:
        noise = 0.5 * np.abs(np.asarray(_stay(prof.astype(W0.dtype), *Ws[0], setup.par), float)
                             - np.asarray(_stay(prof.astype(W0.dtype), *Ws[1], setup.par), float))
    return dict(BV=BV, V=V, noise=noise, W0=np.asarray(W0, float), W1=np.asarray(W1, float))


def residual(params, states, key, profit_fn, setup, replicas=1, entry_setup=None):
    """The Bellman residual |B V-hat - V-hat| at every occupied level of states (B, K + 1) (`bellman_rows`,
    min(Nbar, K) rows per state so that the shapes are fixed). Returns dict(eta, V, noise, count, state, own) over the occupied rows;
    count is the number of firms on the row's level, state the row's index into `states`."""
    states = np.asarray(states, np.int32)
    own, state, valid = rows_of(states, setup.Nbar)
    r = bellman_rows(params, states, own, state, key, profit_fn, setup, replicas, entry_setup)
    return dict(eta=np.abs(r["BV"] - r["V"])[valid], V=r["V"][valid], noise=r["noise"][valid],
                count=states[state, own][valid].astype(float), state=state[valid], own=own[valid])


def probe_stat(r, kind, n_first, names=("uniform", "chains")):
    """The training residual from `residual` at the monitored states, whose first n_first states form the first part.
    kind "max" (with a table): max over the two parts of the largest residual over the largest
    |V-hat| within the part. kind "mean" (without a table): the count-weighted mean residual
    over the rows of the first part (the industry states), over the largest V-hat on the whole probe. Returns
    dict(res, ...) with the parts (named by `names` for "max") and the noise."""
    first = r["state"] < n_first
    if kind == "max":
        out = {}
        for name, m in ((names[0], first), (names[1], ~first)):
            if m.any():
                out[f"res_{name}"] = float(r["eta"][m].max() / max(float(np.abs(r["V"][m]).max()), 1e-12))
        out["res"] = max(out.values())
        return out
    Vs = max(float(np.max(r["V"])), 1e-12)
    w = r["count"] * first
    return dict(res=float((w * r["eta"]).sum() / w.sum() / Vs), noise=float((w * r["noise"]).sum() / w.sum() / Vs),
                res_max_chains=float(r["eta"][first].max() / Vs),
                res_max_near=float(r["eta"][~first].max() / Vs) if (~first).any() else 0.0)


@partial(jax.jit, static_argnames=("setup",))
@_highest
def values_at(params, states, profit_fn, setup):
    """V-hat (B, K + 1) at states, closed forms only (no expectations), NaN where no firm: for the diagnostic dV_rel."""
    lev, mask, _, _, v, _, ex = _closed_at(setup.W_fn(params), jnp.asarray(states, jnp.int32), profit_fn,
                                           setup.par, setup.Nbar)
    return _scatter(lev, mask, jnp.where(ex, setup.par.phi, v), jnp.asarray(jnp.nan, v.dtype), states.shape[1])


# ===================================================================================================== stops, schedules
def at_floor(peak, cfg):
    return peak <= cfg.lr_floor * (1.0 + 1e-7)


def plateau(stats, last_change, peak, it, cfg):
    """The plateau rule of the staircase (window 8, drop 0.1, cut 0.3; the appendix paragraph "Designs with a table
    of profits"). stats: the
    training residuals so far; last_change: the index of the last cut or guard event; it: iterations done. When
    len(stats) - last_change >= 2 window and min(stats[-window:]) > (1 - drop) min(stats[last_change:-window]): cut the
    peak to max(cut peak, lr_floor), or, at the floor and from min_iter on, stop. Returns (peak, last_change, stop)."""
    w = cfg.window
    if len(stats) - last_change >= 2 * w:
        recent, before = min(stats[-w:]), min(stats[last_change:-w])
        if recent > (1.0 - cfg.drop) * before:
            if not at_floor(peak, cfg):
                return max(cfg.cut * peak, cfg.lr_floor), len(stats), False
            if it >= cfg.min_iter:
                return peak, last_change, True
    return peak, last_change, False


def floor_plateau(value, ref, recent, cfg):
    """The stop of the decay design (the paper's table of settings), called with each frozen probe at the floor.
    The first is the reference; once `window` more have come, stop if their minimum is at least (1 - drop) times the
    reference, else the reference becomes the smaller of the two and the count restarts. Returns (ref, recent, stop)."""
    if ref is None:
        return value, [], False
    recent = recent + [value]
    if len(recent) < cfg.window:
        return ref, recent, False
    if min(recent) >= (1.0 - cfg.drop) * ref:
        return ref, recent, True
    return min(ref, min(recent)), [], False


def decay_rate(peak, it, decaying, cfg):
    """The rate after an accepted iteration of the decay design (the paper's table of settings): the decay starts
    once `decay_at` iterations are done (it counts them), then the rate falls by the factor `decay` per accepted
    iteration to lr_floor. A rate at or below lr_floor stays where it is, so a guard event at the floor leaves the
    halved rate in place, as in the research code of the paper. Returns (peak, decaying)."""
    if not decaying:
        return peak, it >= cfg.decay_at
    if peak <= cfg.lr_floor:
        return peak, True
    return max(cfg.lr_floor, peak * cfg.decay), True


def guard(loss_last, accepted, cfg):
    """The guard (Algorithm 2, line 6; the paper's table of settings): from the fifth accepted iteration on, reject
    an iteration whose fit loss exceeds cfg.guard (10) times the median of the last 10 accepted losses, or is NaN.
    `_reject` says what happens then. The research code of the paper also has a second guard, on spikes of the training
    residual; it is left out here."""
    return cfg.guard > 0 and len(accepted) >= 5 and not loss_last <= cfg.guard * float(np.median(accepted[-10:]))


def schedule_replay(cfg, guard_at=(), n=400):
    """The rates and the stop of the decay design on a flat training residual (a test of the schedule), with guard
    events at the iterations in guard_at, fewer than guard_max in a row: a rejected iteration halves the rate and skips
    the decay step and the probe. Returns (rates, iterations at the stop)."""
    peak, decaying, ref, recent, rates = cfg.lr_peak, False, None, [], []
    for it in range(n):
        rates.append(peak)
        if it in guard_at:
            peak *= 0.5
            continue
        floor_now = decaying and at_floor(peak, cfg)
        peak, decaying = decay_rate(peak, it + 1, decaying, cfg)
        if floor_now and it % cfg.probe.every == 0:
            ref, recent, stop = floor_plateau(1.0, ref, recent, cfg)
            if stop:
                return rates, it + 1
    return rates, None


# ===================================================================================================== settings
@dataclass(frozen=True)
class Probe:
    """The monitored states and their training residual (Algorithm 2, line 7). kind "max": `uniform` table states drawn
    once and the first `chains` industries (with a table); kind "mean": `chains` industry states and `near` perturbed
    ones, frozen at the first probe at the floor when freeze = "floor" (without a table). draws None: the run's
    expectations; replicas 2 averages two sets of draws for the targets and uses 2 draws sets for entry."""
    kind: str = "max"
    every: int = 1
    uniform: int = 4096
    chains: int = 1024
    near: int = 0
    draws: Any = None
    replicas: int = 1
    freeze: str = "never"


@dataclass(frozen=True)
class Config:
    """Settings of Algorithm 2. The defaults are the paper's design with a table of profits at M = 5; the
    presets `profit_table_design` and `price_game_design` give the three designs of the notebooks."""
    Nbar: int
    par: P.Params = P.Params()
    table: bool = True           # profits and random training states from the table of every industry state
    every_state: bool = False    # train every state of the table, with exact expectations
    width: int = 256
    depth: int = 3
    draws: int = 64              # stratified draws per expectation (ignored with every_state)
    steps: int = 6000            # Adam steps per fit (a multiple of inner)
    inner: int = 8               # constant-rate chunks per fit, geometric from the peak to lr_floor (1: one rate)
    batch: int = 1024            # minibatch rows, drawn with replacement
    schedule: str = "staircase"  # "staircase" (plateau cuts and stop) or "decay" (fixed decay, stop on frozen probes)
    lr_peak: float = 1e-3
    lr_floor: float = 1e-5
    window: int = 8              # plateau: iterations (staircase) or probes (decay) ...
    drop: float = 0.1            # ... over which the residual must fall by this share ...
    cut: float = 0.3             # ... else the peak is cut by this factor (staircase)
    decay_at: int = 60           # "decay": iterations at lr_peak before the decay
    decay: float = 0.93          # "decay": factor per iteration down to lr_floor
    states: SampledStates = SampledStates()
    probe: Probe = Probe()
    min_iter: int = 30
    max_iter: int = 200
    polish: int = 10             # iterations with exit and entry from a frozen copy after the stop
    polish_lr: float = 1e-4      # the peak during the polish and the ordinary iterations after it
    unfreeze: int = 1            # ordinary iterations after the polish
    guard: float = 0.0           # > 0: the guard with this factor (10 in the paper's design without a table); 0: off
    guard_max: int = 3           # rejections in a row (at least 1) after which the run goes back (`_reject`)
    seed: int = 0
    max_evals: int = MAX_EVALS

    def __post_init__(self):
        if self.schedule not in ("staircase", "decay"):
            raise ValueError(f"schedule must be 'staircase' or 'decay', not {self.schedule!r}")
        if self.inner > 1 and self.steps % self.inner:
            raise ValueError(f"steps ({self.steps}) must be a multiple of inner ({self.inner})")
        if self.every_state and not self.table:
            raise ValueError("every_state needs the table")
        if self.probe.kind not in ("max", "mean") or self.probe.freeze not in ("never", "floor"):
            raise ValueError(f"probe kind {self.probe.kind!r} or freeze {self.probe.freeze!r} unknown")
        if self.probe.uniform > 0 and not self.table:
            raise ValueError("uniform monitored states need the table")
        if self.schedule == "staircase" and self.probe.every != 1:
            raise ValueError("the staircase reads the training residual of every iteration: probe.every must be 1")


def profit_table_design(Nbar, M=5.0, every_state=False, seed=0):
    """The paper's design with a table of profits (the appendix paragraph "Designs with a table of profits"): Config's
    defaults, c0 = 20 and Nscale = 1 at every M.
    every_state=True trains every state with exact expectations (notebook 02)."""
    return Config(Nbar=Nbar, par=P.params(M=float(M)), every_state=every_state, seed=seed)


def price_game_design(Nbar, M, seed=0):
    """The paper's design without a table (its table of settings): profits from the price game at
    each state, perturbed random states, 3,000 Adam steps at one rate, 3e-3 then x 0.93 per iteration from iteration 60
    to 1e-5, the residual every 5 iterations on 512 industry states and 256 perturbed ones (256 draws, two replicas),
    the stop on 4 frozen probes at the floor, no polish, the guard at 10."""
    return Config(Nbar=Nbar, par=P.params(M=float(M)), table=False, steps=3000, inner=1, lr_peak=3e-3,
                  schedule="decay", window=4, drop=0.05,
                  states=SampledStates(burn=50, random="perturb", adv_after=0),
                  probe=Probe(kind="mean", every=5, uniform=0, chains=512, near=256, draws=256, replicas=2,
                              freeze="floor"),
                  max_iter=220, polish=0, unfreeze=0, guard=10.0, seed=seed)


def quick(cfg):
    """The CI size of a preset (QUICK mode): width 32, 96 steps in 8 chunks (or 64 at one rate), 512 new and 1,024
    fitted states, 128 industries with burn-in 5, 8 draws, a small probe every iteration, 3 iterations and a polish of
    1 + 1 where the design has one."""
    pr = cfg.probe
    if pr.kind == "max":
        pr = replace(pr, uniform=256, chains=128)
    else:
        pr = replace(pr, every=1, chains=64, near=32, draws=16)
    return replace(cfg, width=32, steps=96 if cfg.inner > 1 else 64, draws=8,
                   states=replace(cfg.states, n_new=512, fitted=1024, buffer=2048, n_chains=128, burn=5),
                   probe=pr, min_iter=0, max_iter=3, polish=min(cfg.polish, 1), unfreeze=min(cfg.unfreeze, 1))


# ===================================================================================================== the loop
@dataclass
class IterState:
    """Everything a run carries from one iteration to the next (saved by `save_state` for resumption)."""
    params: Any
    opt_state: Any
    peak: float
    key: Any
    it: int = 0
    phase: str = "train"             # "train", then "polish" and "ordinary"
    left: int = 0                    # iterations left in the polish or the ordinary phase
    frozen: Any = None               # the copy whose exit and entry decisions the polish uses
    aux: Any = None                  # the industries, the buffer and the NumPy Generator of the states function
    stats: list = field(default_factory=list)       # training residuals of the staircase
    last_change: int = 0             # index into stats where the plateau window starts (a cut or a guard event)
    decaying: bool = False           # "decay": the decay has started
    probe_set: Any = None            # "mean" probe: the frozen monitored states and the size of their first part
    ref: Any = None                  # "decay": the reference of the floor plateau ...
    recent: list = field(default_factory=list)      # ... and the probes since
    accepted: list = field(default_factory=list)    # loss_last of accepted iterations (the guard)
    rejected: int = 0                # rejections in a row
    good: Any = None                 # where the guard goes back to: (iteration, parameters, Adam state, accepted) of
                                     # the last iteration with a training residual whose next fit was accepted
    history: list = field(default_factory=list)
    stop: Any = None                 # why training stopped: "plateau" or "max_iter"
    status: Any = None               # set when the run is over (= stop)
    params_stop: Any = None          # the parameters at the stop, before the polish


@dataclass
class Result:
    params: Any
    st: IterState
    status: str
    history: list
    timing: dict
    chains: Any = None
    params_stop: Any = None


@dataclass
class Run:
    """What `build` makes from a Config: the jitted functions' static setup, the profit function, the scales, the
    states function, the monitored states, the probe's setups, and the fit."""
    setup: Setup
    profit_fn: Any
    scales: nn.Scales
    states_fn: Callable
    uniform: Any = None
    probe_setup: Any = None
    entry_setup: Any = None
    fit_fn: Callable = fit


def build(cfg, profit_fn=None, new_states=None):
    """The Run of cfg. profit_fn replaces the package's profits (notebook 04 passes its inline price game); new_states
    replaces the package's new-states function (notebook 03 passes its inline one)."""
    par, Nbar = cfg.par, cfg.Nbar
    if profit_fn is None:
        profit_fn = profit_from_table(Nbar, par) if cfg.table else GameProfit(Nbar, par)
    scales = scales_from_table(Nbar, par) if cfg.table else scales_from_game(Nbar, par)
    sfn = E.Exact() if cfg.every_state else E.Sampled(cfg.draws)
    setup = Setup(par, Nbar, scales, nn.continuation, sfn, cfg.max_evals)
    if cfg.every_state:
        states_fn = TS.every_state(Nbar, par)
    else:
        if new_states is None:
            new_states = (TS.table_states if cfg.states.random == "explore" else TS.game_states)(cfg.states, Nbar, par)
        states_fn = TS.with_buffer(new_states, cfg.states, Nbar, par)
    pr = cfg.probe
    uniform = None
    if pr.uniform > 0:
        sp = state_space(Nbar, par.K)
        rng = np.random.default_rng(cfg.seed + 104729)          # drawn once
        uniform = sp.s[np.sort(rng.choice(sp.S, min(pr.uniform, sp.S), replace=False))].astype(np.int32)
    probe_setup = setup if pr.draws is None else replace(setup, successors_fn=E.Sampled(int(pr.draws)))
    entry_setup = None
    if pr.replicas > 1 and pr.draws is not None:
        entry_setup = replace(setup, successors_fn=E.Sampled(int(pr.draws) * pr.replicas))
    return Run(setup, as_pytree(profit_fn), scales, states_fn, uniform, probe_setup, entry_setup)


def init_state(cfg, init_params=None):
    """IterState at Phi^0 (nn.init, or init_params) with a fresh Adam state."""
    key, k0 = jax.random.split(jax.random.PRNGKey(cfg.seed))
    params = init_params if init_params is not None else nn.init(k0, nn.NNConfig(cfg.width, cfg.depth), cfg.par.K)
    return IterState(params=params, opt_state=ADAM.init(params), peak=float(cfg.lr_peak), key=key)


def _sync(x):
    jax.block_until_ready(x)
    return time.perf_counter()


def probe(st, cfg, run, params, key):
    """The training residual of `params` at the monitored states (`Probe`), and the diagnostic dV_rel = max |V-hat_new
    - V-hat_old| / max |V-hat_new| there. Returns (record, probe_set)."""
    pr = cfg.probe
    chains = st.aux["chains"]
    probe_set = st.probe_set
    if pr.kind == "max":                                          # the uniform table states, then the industries
        H = chains[:pr.chains] if run.uniform is None else np.concatenate([run.uniform, chains[:pr.chains]])
        nf = 0 if run.uniform is None else len(run.uniform)
    elif probe_set is not None:
        H, nf = probe_set
    else:
        rng = st.aux["rng"]
        Hs = chains[rng.choice(len(chains), min(pr.chains, len(chains)), replace=False)]
        H = np.concatenate([Hs, TS.perturb(rng, chains, pr.near, cfg.Nbar, cfg.par.K)]).astype(np.int32)
        nf = len(Hs)
        if pr.freeze == "floor" and st.decaying and at_floor(st.peak, cfg):
            probe_set = (H, nf)                                   # frozen once the floor is reached
    r = residual(params, H, key, run.profit_fn, run.probe_setup, pr.replicas, run.entry_setup)
    rec = probe_stat(r, pr.kind, nf)
    Vn = np.asarray(values_at(params, jnp.asarray(H), run.profit_fn, run.setup))
    Vo = np.asarray(values_at(st.params, jnp.asarray(H), run.profit_fn, run.setup))
    rec["dV_rel"] = float(np.nanmax(np.abs(Vn - Vo)) / np.nanmax(np.abs(Vn)))
    rec["frozen"] = probe_set is not None and pr.kind == "mean"
    return rec, probe_set


def iterate(st, cfg, run):
    """One iteration of Algorithm 2 (lines 2-7) in the phase of st ("train", "polish" or "ordinary"). Returns
    (st, record). A rejected iteration (the guard) skips the probe; `_reject` sets the parameters, the Adam state and
    the rate for the next one."""
    setup, prof, Nbar = run.setup, run.profit_fn, cfg.Nbar
    key, k_st, k_dec, k_tgt, k_fit, k_adv, k_pr = jax.random.split(st.key, 7)
    t0 = time.perf_counter()
    p0, frozen = st.params, st.frozen
    # line 2: training states, the industries moving under Phi^j
    aux, train, n, _ = run.states_fn(st.aux, lambda s, k: step_at(p0, s, k, prof, setup), k_st)
    t1 = time.perf_counter()
    # line 3: policies at Phi^j, held fixed (exit and entry from the frozen copy in the polish)
    dec = decisions_at(p0, train, k_dec, prof, setup, frozen)
    t2 = _sync(dec)
    # line 4: targets at every occupied level of every training state
    own, state, valid = rows_of(train[:n], Nbar)
    own, state = own[valid], state[valid]
    R = len(own)
    cap, blk = bucket(R, setup.block(), fixed=run.states_fn.fixed)
    own_p = jnp.asarray(np.concatenate([own, np.repeat(own[:1], cap - R)]))
    state_p = jnp.asarray(np.concatenate([state, np.repeat(state[:1], cap - R)]))
    train_j = jnp.asarray(train)
    W0t, W1t = targets_at(p0, dec, train_j, own_p, state_p, k_tgt, prof, setup, blk, policy_params=frozen)
    t3 = _sync(W0t)
    # line 5: the regression
    batch = make_batch(train_j, own_p, state_p, W0t, W1t, run.scales, R)
    params, opt_state, loss = run.fit_fn(p0, st.opt_state, batch, st.peak, cfg, k_fit)
    t4 = _sync(params)
    rec = dict(it=st.it, phase=st.phase, peak=st.peak, states=int(n), rows=int(R), loss_last=loss, t_states=t1 - t0,
               t_decisions=t2 - t1, t_targets=t3 - t2, t_fit=t4 - t3, guard=False)
    idx = st.it
    st = replace(st, key=key, aux=aux, it=st.it + 1)
    # line 6: the guard
    if st.phase == "train" and guard(loss, st.accepted, cfg):
        st, back_to = _reject(st, cfg)
        rec.update(guard=True, back_to=back_to, peak_next=st.peak, seconds=time.perf_counter() - t0)
        if st.it >= cfg.max_iter:
            st = _end_training(st, cfg, "max_iter")
        st.history.append(rec)
        return st, rec
    # the industries move on under the new NNs (the designs with a table), then line 7: the training residual
    aux = TS.after_fit(aux, lambda s, k: step_at(params, s, k, prof, setup), k_adv, cfg.states, cfg.par)
    st = replace(st, aux=aux)
    if idx % cfg.probe.every == 0 or idx == cfg.max_iter - 1 or st.phase != "train":
        pr, probe_set = probe(st, cfg, run, params, k_pr)
        rec.update(pr)
        st = replace(st, probe_set=probe_set)
    rec["t_probe"] = time.perf_counter() - t4
    last = st.history[-1] if st.history else {}
    if cfg.guard > 0 and "res" in last:              # Phi^j has a training residual, and the fit from it is accepted
        st = replace(st, good=(last["it"], p0, st.opt_state, st.accepted))
    st = replace(st, params=params, opt_state=opt_state, rejected=0)
    if st.phase == "train":
        st = _schedule(replace(st, accepted=st.accepted + [loss]), cfg, rec)
    else:
        st = _next_phase(replace(st, left=st.left - 1), cfg)
    rec.update(peak_next=st.peak, seconds=time.perf_counter() - t0)
    st.history.append(rec)
    return st, rec


def _reject(st, cfg):
    """The state after a rejected iteration: Phi^j and its Adam state stay, and the rate is halved. If Phi^j itself is
    bad, every later fit to its targets fails too, and the rate falls to zero. So after guard_max rejections in a row
    the run goes back to `st.good`: its parameters, Adam state and accepted losses, at half the rate from before the
    rejections (at least lr_floor). If it comes back to the same iteration a second time, the list of accepted losses
    starts empty, so every series of rejections ends. This step is not in Algorithm 2: the paper's runs never had three
    rejections in a row, but a later run of the research code at M = 100 got stuck without it. Returns (st, the
    iteration it goes back to or None)."""
    st = replace(st, peak=st.peak * 0.5, last_change=len(st.stats), rejected=st.rejected + 1)
    if st.rejected < cfg.guard_max:
        return st, None
    it, params, opt_state, accepted = st.good or (None, st.params, st.opt_state, [])  # None: a checkpoint without one
    peak = max(cfg.lr_floor, st.peak * 2.0 ** (st.rejected - 1))
    return replace(st, params=params, opt_state=opt_state, peak=peak, rejected=0, accepted=accepted,
                   good=(it, params, opt_state, [])), it


def _schedule(st, cfg, rec):
    """The rate of the next iteration and the stop, after an accepted training iteration (rec holds its probe)."""
    peak, stop = st.peak, False
    if cfg.schedule == "staircase":
        stats = st.stats + [rec["res"]]
        peak, last_change, stop = plateau(stats, st.last_change, peak, st.it, cfg)
        st = replace(st, stats=stats, last_change=last_change)
    else:
        floor_now = st.decaying and at_floor(peak, cfg)
        if floor_now and rec.get("frozen"):
            ref, recent, stop = floor_plateau(rec["res"], st.ref, st.recent, cfg)
            st = replace(st, ref=ref, recent=recent)
        peak, decaying = decay_rate(peak, st.it, st.decaying, cfg)
        st = replace(st, decaying=decaying)
    st = replace(st, peak=peak)
    if stop:
        return _end_training(st, cfg, "plateau")
    if st.it >= cfg.max_iter:
        return _end_training(st, cfg, "max_iter")
    return st


def _end_training(st, cfg, why):
    """The stop of the training phase: the polish follows if the design has one (also after max_iter, as in the
    research code of the paper)."""
    st = replace(st, stop=why, params_stop=st.params)
    if cfg.polish > 0:
        return replace(st, phase="polish", left=cfg.polish, frozen=st.params, peak=cfg.polish_lr)
    return replace(st, status=why)


def _next_phase(st, cfg):
    if st.left > 0:
        return st
    if st.phase == "polish" and cfg.unfreeze > 0:
        return replace(st, phase="ordinary", left=cfg.unfreeze, frozen=None)
    return replace(st, status=st.stop, frozen=None)


def progress_line(rec, last=None):
    """One line of progress for the record of an iteration: its index, phase, peak rate, training residual and dV_rel,
    fit loss and seconds. The design without a table computes the residual only every `probe.every` iterations; on an
    iteration without it the line shows `last`, the latest record with a residual, and the index it comes from."""
    src = rec if "res" in rec else last
    if src is None:
        res = f"res {'-':>8} dV {'-':>7}"
    else:
        res = f"res {src['res']:.2e} dV {src['dV_rel']:.1e}" + ("" if src is rec else f" (it {src['it']})")
    return (f"it {rec['it']:4d} {rec['phase']:8s} peak {rec['peak']:.1e} {res} loss {rec['loss_last']:.2e} "
            f"{rec['seconds']:.1f}s" + (" GUARD" if rec["guard"] else "")
            + (f", back to it {rec['back_to']}" if rec.get("back_to") is not None else ""))


def solve(cfg, *, profit_fn=None, new_states=None, run=None, st=None, init_params=None, callback=None, verbose=0):
    """Algorithm 2: `iterate` until the stop, then the polish. profit_fn and new_states override the package's (see
    `build`); run replaces the whole Run (tests); st resumes a run. callback(st, record) runs after each iteration
    (checkpoints, monitoring); its time is excluded from the run time. verbose > 0 prints `progress_line` at
    iterations 0, verbose, 2 verbose, ..., at the stop and at the end; with verbose a multiple of probe.every these
    are iterations with a training residual. timing: train_s (to the stop), polish_s (the polish and the ordinary
    iterations after it) and run_s, their sum."""
    run = run or build(cfg, profit_fn, new_states)
    if st is None:
        st = init_state(cfg, init_params)
    elif st.phase == "train":                  # resume training, for example with a larger max_iter
        st = replace(st, status=None, stop=None)
    t_start = time.perf_counter()
    t_cb, t_train, secs, last = 0.0, None, [], None
    while st.status is None:
        st, rec = iterate(st, cfg, run)
        secs.append(rec["seconds"])
        last = rec if "res" in rec else last
        ended = rec["phase"] == "train" and (st.phase != "train" or st.status is not None)
        if ended:
            t_train = time.perf_counter() - t_start - t_cb
        if verbose and (rec["it"] % verbose == 0 or ended or st.status):
            print(progress_line(rec, last) + (f"  stop: {st.stop}" if ended else ""), flush=True)
        if callback is not None:
            tc = time.perf_counter()
            callback(st, rec)
            t_cb += time.perf_counter() - tc
    run_s = time.perf_counter() - t_start - t_cb
    t_train = run_s if t_train is None else t_train
    later = secs[1:6] if len(secs) > 1 else secs
    timing = dict(run_s=run_s, train_s=t_train, polish_s=run_s - t_train, callback_s=t_cb, iterations=len(secs),
                  train_iterations=sum(r["phase"] == "train" for r in st.history), first_iter_s=secs[0],
                  compile_s_est=max(0.0, secs[0] - float(np.median(later))), median_iter_s=float(np.median(secs)),
                  guards=sum(bool(r["guard"]) for r in st.history))
    return Result(params=st.params, st=st, status=st.status, history=st.history, timing=timing,
                  chains=(st.aux or {}).get("chains"), params_stop=st.params_stop)


# ===================================================================================================== checkpoints
def save_state(path, st):
    """Write an IterState (parameters, Adam state, industries and buffer, history) with pickle, arrays on the host."""
    with open(path, "wb") as f:
        pickle.dump(jax.device_get(st), f)


def load_state(path):
    """Read an IterState written by `save_state`; arrays go back to JAX with their dtypes."""
    with open(path, "rb") as f:
        st = pickle.load(f)
    to_j = lambda t: jax.tree_util.tree_map(lambda a: jnp.asarray(a) if isinstance(a, np.ndarray) else a, t)  # noqa
    return replace(st, params=to_j(st.params), opt_state=to_j(st.opt_state), key=jnp.asarray(st.key),
                   frozen=to_j(st.frozen), params_stop=to_j(st.params_stop), good=to_j(st.good))
