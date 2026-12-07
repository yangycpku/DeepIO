# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# This is notebook 02 of the tutorial notebooks for Xu and Yang (2026), "Markov Perfect Industry Dynamics with Deep
# Learning". All notebooks are available at [github.com/yangycpku/DeepIO](https://github.com/yangycpku/DeepIO).
#
# **Running on Colab?** Choose a GPU runtime (Runtime > Change runtime type). Then run the setup cell below to clone the
# repository and install the `deepio` package.

# %% jupyter={"source_hidden": true} cellView="form"
#@title Colab setup (run once; outside Colab this cell does nothing)
# Clone the repository and install the deepio package.
import os
import subprocess
import sys


def clone_repository(target, url="https://github.com/yangycpku/DeepIO.git", ref="main"):
    """Clone the repository into `target`. While the repository is private, git gets a read-only token from the
    Colab secret GH_TOKEN through environment variables, so the token never enters the command line, .git/config or
    a variable of the notebook. A failed clone leaves no directory behind, so the cell can run again."""
    import base64
    import shutil
    from google.colab import userdata
    try:
        token = userdata.get("GH_TOKEN")               # read-only token while the repository is private
    except Exception:
        token = None                                   # no secret: clone without a token (public repository)
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    secrets = []
    if token:
        auth = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        env.update(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="http.extraHeader",
                   GIT_CONFIG_VALUE_0=f"Authorization: Basic {auth}")
        secrets = [token, auth]
    returncode, message = 1, "interrupted"
    try:
        result = subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", ref, url, target], env=env,
                                capture_output=True, text=True)
        returncode, message = result.returncode, result.stderr
        for secret in secrets:
            message = message.replace(secret, "***")
    finally:                                           # also after an interrupt: drop the secrets and a partial clone
        token = auth = env = secrets = secret = result = None
        if returncode:
            shutil.rmtree(target, ignore_errors=True)
    if returncode:
        raise RuntimeError("git clone failed: " + message)


if "google.colab" in sys.modules:
    REPO = "/content/DeepIO"
    # If a float64 computation crashes on a G4 GPU with CUDA_ERROR_ILLEGAL_ADDRESS (seen with some JAX versions),
    # uncomment the next line, restart the runtime and run the notebook again. The line turns off GEMM autotuning, at
    # about 50 percent more time per iteration.
    # os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false"
    if not os.path.isdir(REPO):
        clone_repository(REPO)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", REPO], check=True)
    sys.path.insert(0, REPO)                           # import deepio from the clone in this running kernel


# %% [markdown]
# # 02. Deep learning method I: NNs replace the table
#
# The deep learning method of the paper is value function iteration, like the conventional method of notebooks 00 and
# 01. Its Algorithm 2 reads:
#
# 1. for $j = 0, 1, 2, \dots$
# 2. advance the simulated industries a few periods; draw random states and their successors (training states)
# 3. compute investment, exit and entry at these states from the current NN parameters $\Phi^j$; hold them fixed
#    (policies)
# 4. compute the targets, the right side of equation (W) of notebook 01 at the current NNs (exact or sampled sums)
# 5. take gradient steps on the loss from $\Phi^j$ to obtain $\Phi^{j+1}$ (regression)
# 6. optionally, if the loss rises tenfold, undo the iteration and halve the learning rate (guard)
# 7. stop when the training residual stops falling at the smallest learning rate, or after a fixed number of
#    iterations
#
# It differs from the conventional method in three lines: the training states (line 2), the targets (line 4) and the
# update (line 5). This notebook changes line 5. Two NNs take the place of the value table, and a regression fits them
# to these targets. Everything else stays as in notebook 01: the NNs are trained at every state at $\bar N = 4$, and
# every expectation is an exact sum. So the result can be checked against the exact MPE of notebook 00. Notebook 03
# changes lines 2 and 4.
#
# ## The NNs and the targets
#
# Two NNs approximate the continuation values of equation (W) of notebook 01, after a failure and the gain of a
# success,
# $$W(0 \mid \omega, s) \approx \hat W^0(\omega, s; \Phi), \qquad \Delta W(\omega, s) \approx \Delta \hat W(\omega, s;
#   \Phi), \tag{Wnn}$$
# where $\Phi$ collects the NN parameters. Their input is the state vector: the own level as a unit vector, the
# rivals' counts on each level and by distance from the own level, and the number of firms. With $o_0$ and $o_1$ the
# outputs of the two NNs, $\hat W^0 = \phi\, e^{o_0}$ and $\Delta \hat W = 2 M o_1$, clipped so that $\phi \le \hat W^0$
# and $\hat W^0 + \Delta \hat W \le \max \pi / (1 - \beta)$, the value of earning the largest profit in the table
# forever. The value and the policies follow
# in closed form, as in the conventional method: investment $\hat x$ is equation (x) with $\max\{\Delta \hat W, 0\}$,
# $$\hat V(\omega, s) = \max\Big\{\phi,\ \pi(\omega, s) - \hat x + \beta\big(\hat W^0 + \rho(\hat x)\, \Delta
#   \hat W\big)\Big\}, \tag{Vhat}$$
# a firm exits where the second term is at most $\phi$, and the entrant enters where its value (Ve), computed with
# $\hat V$, is at least $\phi^e$. In iteration $j$ the targets are the right side of (W) with $\hat V^j$, the value at
# the current parameters $\Phi^j$:
# $$W^j(\nu \mid \omega, s) = \sum_{\zeta \in \{0, 1\}} \delta^{\zeta} (1 - \delta)^{1 - \zeta}\, \mathbb{E}\Big[\hat
#   V^j\big(\min\{\omega + \nu - \zeta, K\},\ s'\big) \,\Big|\, \omega, s\Big], \qquad \nu \in \{0, 1\}. \tag{targets}$$
# This is the Bellman step of notebook 01 with $\hat V^j$ as its value function. The regression lowers the loss
# $$\sum_{(\omega, s)} \Big(w_0 \big[o_0 - \ln(W^j(0 \mid \omega, s)/\phi)\big]^2 + w_1 \big[o_1 - \Delta W^j(\omega,
#   s)/(2M)\big]^2\Big), \quad w_0 = 1 + \Big(\frac{W^j(0 \mid \cdot)}{c_0}\Big)^2, \quad w_1 = \Big(1 +
#   \frac{|\Delta W^j|}{c_0}\Big)^{-2}, \tag{fit}$$
# with $c_0 = 20$. The weight $w_0$ asks for absolute accuracy where $W(0 \mid \cdot)$ is large and relative accuracy
# where it is small, near $\phi$, where exit is decided. The weight $w_1$ puts most weight on small gains, near $1/(\beta
# a) = 0.36$, below which a firm does not invest.
#
# ## What the regression needs
#
# - Each NN has three layers of 256 units, each an affine map followed by the SiLU function
#   $\mathrm{SiLU}(z) = z / (1 + e^{-z})$ on each element, and a linear output. The two NNs have 303,106 parameters.
# - The output layers start at zero, so $\hat W^0 = \phi$ and $\Delta \hat W = 0$ at the start.
# - Adam is a gradient method. Each step moves $\Phi$ against the gradient of the loss on a minibatch of 1,024 rows
#   drawn at random, scaled by running averages of the gradient. The learning rate sets the size of the step.
# - Each iteration takes 6,000 steps in eight chunks whose rate falls geometrically from a peak to $10^{-5}$, so that
#   the NNs come close to their targets.
# - A fit is never exact, so the change between iterations does not fall to the tolerance of notebook 00. The training
#   residual measures progress instead: the largest Bellman residual $|\mathcal{B}\hat V - \hat V|$, relative to the
#   largest value, at the monitored states (4,096 states drawn once and the current states of 1,024 simulated
#   industries). Here $\mathcal{B}\hat V$ is the right side of (bellman) of notebook 00 with $\hat V$ in (W): the value
#   that one step of the conventional method gives from $\hat V$. When the training residual has not fallen by 10
#   percent over eight iterations, the peak rate falls by the factor 0.3; when this happens at the peak $10^{-5}$,
#   training stops.
# - Exit and entry decisions near indifference can flip from one iteration to the next. So ten iterations then take
#   every exit and entry decision from a frozen copy of the NNs (the polish). With these decisions held fixed, the
#   Bellman step is a contraction, and the values settle. One ordinary iteration follows.
# - The NNs compute in single precision (float32), with full float32 accuracy in matrix products.

# %%
import os
import time
from functools import partial

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax

from deepio import accuracy as A, checks, conventional as C, data, dl, nn, training_states as TS
from deepio.states import state_space

jax.config.update("jax_default_matmul_precision", "highest")    # float32 matrix products in full float32 on GPUs
QUICK = os.environ.get("DEEPIO_QUICK") == "1"                    # set by the tests: a tiny run on a CPU
plt.rcParams.update({"font.size": 12, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})
checks.show_hardware()

cfg = dl.profit_table_design(4, every_state=True)               # the paper's NNs and fit; every state at Nbar = 4
if QUICK:
    cfg = dl.quick(cfg)                                          # width 32, 96 Adam steps, 3 iterations
par, Nbar, K, cs = cfg.par, cfg.Nbar, cfg.par.K, cfg.states
prof = dl.profit_from_table(Nbar, par)                           # pi(omega, s) read from the table of profits
scales = dl.scales_from_table(Nbar, par)                         # phi, 2M, c0 = 20 and the clip of the outputs
setup = dl.Setup(par, Nbar, scales)                              # exact expectations, as in notebook 01
states = state_space(Nbar, K).s.astype(np.int32)                 # every industry state
own, state, valid = dl.rows_of(states, Nbar)                     # one training row per occupied level of a state
own, state = jnp.asarray(own[valid]), jnp.asarray(state[valid])
BLOCKS = 2                                                       # the rows run in two blocks to bound the memory
rng = np.random.default_rng(cfg.seed + 104729)                   # the 4,096 monitored states, drawn once
uniform = states[np.sort(rng.choice(len(states), min(cfg.probe.uniform, len(states)), replace=False))]
key, k0 = jax.random.split(jax.random.PRNGKey(cfg.seed))
params = nn.init(k0, nn.NNConfig(cfg.width, cfg.depth), K)       # Phi^0: zero output layers
print(f"Nbar = {Nbar}: {len(states):,} industry states, {len(own):,} training rows; two NNs of {cfg.depth} x "
      f"{cfg.width} units, {nn.n_params(params):,} parameters; {cfg.steps:,} Adam steps per iteration")

# %% [markdown]
# ## Algorithm 2, written out
#
# The four cells below are the loop. The first holds the targets (line 4). The policies of line 3 come from
# `dl.decisions_at`, which applies (x), the exit rule and (Ve) at a batch of states.
#
# The cells use a few JAX tools beyond those of notebook 01. `jax.value_and_grad(f)` returns $f$ and its gradient
# with respect to the NN parameters, computed by automatic differentiation. `jax.lax.scan` runs the Adam steps as one
# compiled loop, and `jax.lax.map` runs a function over blocks of rows one block at a time. JAX draws random numbers
# from explicit keys, which `jax.random.split` divides into independent keys. `partial(jax.jit,
# static_argnames="nsteps")` compiles a function once for each value of `nsteps`.

# %%
@jax.jit
def targets(params, dec, frozen=None):
    """Line 4: W^j(0) and W^j(1), equation (targets), at every training row: `C.bellman`, the Bellman step of notebook
    01, with V-hat^j of equation (Vhat) as the value function and the rivals' policies dec at the row's state. In the
    polish (frozen given), stay or exit at the successors comes from the frozen copy."""
    policy = None if frozen is None else nn.continuation(frozen, scales)
    value_fn = dl.vhat_fn(nn.continuation(params, scales), prof, par, policy_W_fn=policy)

    def block(rows):
        o, i = rows
        s = jnp.asarray(states)[i]
        out = C.bellman(value_fn, o, s, dec.x[i], dec.exit[i], dec.entry[i].astype(jnp.float32), prof(o, s), par,
                        Nbar)
        return out["W0"], out["W1"]
    W0, W1 = jax.lax.map(block, (own.reshape(BLOCKS, -1), state.reshape(BLOCKS, -1)))
    return W0.ravel(), W1.ravel()

# %% [markdown]
# The regression (line 5) runs Adam on the loss (fit). `dl.make_batch` builds the inputs of the NNs, the targets in
# the scale of the outputs and the weights $w_0$, $w_1$, and `nn.loss` is (fit) on a minibatch.

# %%
adam = optax.scale_by_adam(b1=np.float32(0.9), b2=np.float32(0.999))     # Adam's running averages


@partial(jax.jit, static_argnames="nsteps")
def adam_steps(params, opt_state, rows, n, key, lr, nsteps):
    """nsteps Adam steps at the learning rate lr, each on cfg.batch rows drawn at random from the n rows."""
    def step(carry, k):
        p, s = carry
        idx = jax.random.randint(k, (cfg.batch,), 0, n, dtype=jnp.int32)
        loss, grad = jax.value_and_grad(nn.loss)(p, {name: a[idx] for name, a in rows.items()})
        update, s = adam.update(grad, s, p)
        return (jax.tree_util.tree_map(lambda a, u: a - lr * u, p, update), s), loss
    (params, opt_state), losses = jax.lax.scan(step, (params, opt_state), jax.random.split(key, nsteps))
    return params, opt_state, losses


def regression(params, opt_state, batch, peak, key):
    """Line 5: cfg.steps Adam steps from Phi^j in cfg.inner chunks, the rate falling geometrically from the peak to
    cfg.lr_floor. Returns the new parameters, Adam's state and the mean loss over the last tenth of the steps."""
    low = min(cfg.lr_floor, peak)
    rates = [peak * (low / peak) ** (j / (cfg.inner - 1)) for j in range(cfg.inner)]
    losses = []
    for lr, k in zip(rates, jax.random.split(key, cfg.inner)):
        params, opt_state, ls = adam_steps(params, opt_state, batch.arrays(), batch.n, k, jnp.asarray(lr, jnp.float32),
                                           nsteps=cfg.steps // cfg.inner)
        losses.append(ls)
    losses = jnp.concatenate(losses)
    return params, opt_state, float(losses[-max(1, len(losses) // 10):].mean())

# %% [markdown]
# The training residual (line 7) is computed at the monitored states after the fit. The simulated industries start
# with one firm on the entry level and move four periods under the new NNs after each fit. `dl.residual` returns
# $|\mathcal{B}\hat V - \hat V|$ at every firm of a batch of states, and `dl.plateau` applies the stopping rule.

# %%
def move_industries(chains, params, key):
    """The cfg.states.n_chains industries, cs.adv_after periods on under the NNs (after a burn-in at the first call)."""
    sim_step = lambda s, k: dl.step_at(params, s, k, prof, setup)    # noqa: E731  one period under the NN policies
    k_burn, k_adv = jax.random.split(key)
    if chains is None:
        chains, _ = TS.advance(TS.start(cs.n_chains, par), sim_step, k_burn, cs.burn)
    chains, _ = TS.advance(chains, sim_step, k_adv, cs.adv_after)
    return chains


def training_residual(params, chains, key):
    """Line 7: max |B V-hat - V-hat| / max |V-hat| at the uniform states and at the industries; the larger of the two."""
    monitored = np.concatenate([uniform, chains[:cfg.probe.chains]])
    return dl.probe_stat(dl.residual(params, monitored, key, prof, setup), "max", len(uniform))["res"]

# %% [markdown]
# The loop runs lines 2 to 7 until the stop, then the polish. Every tenth iteration and every iteration of the polish
# print a line: the iteration (counted from 0), the phase, the peak learning rate, the training residual (res), the
# loss and the seconds of the iteration. The first iteration also compiles the functions.

# %%
opt_state = adam.init(params)
peak, stats, last_cut, chains = cfg.lr_peak, [], 0, None
phase, frozen, left, it = "train", None, 0, 0
t_start = time.perf_counter()
while phase != "done":
    t_it = time.perf_counter()
    # keys and seeds as in dl.iterate and dl.build, so that this loop and dl.solve give the same parameters to within
    # 1e-6 (tested)
    key, k_states, k_dec, k_tgt, k_fit, k_adv, k_res = jax.random.split(key, 7)
    # line 2: the training states are every state here (notebook 03 draws them)
    dec = dl.decisions_at(params, states, k_dec, prof, setup, frozen)                   # line 3: policies
    W0, W1 = targets(params, dec, frozen)                                               # line 4: targets
    batch = dl.make_batch(jnp.asarray(states), own, state, W0, W1, scales, len(own))
    params, opt_state, loss = regression(params, opt_state, batch, peak, k_fit)         # line 5: regression
    chains = move_industries(chains, params, k_adv)
    res = training_residual(params, chains, k_res)                                      # line 7: training residual
    if it % 10 == 0 or phase != "train":
        print(f"it {it:4d} {phase:8s} peak {peak:.1e} res {res:.2e} loss {loss:.2e} {time.perf_counter() - t_it:.1f}s",
              flush=True)
    it += 1
    if phase == "train":
        stats.append(res)
        peak, last_cut, stop = dl.plateau(stats, last_cut, peak, it, cfg)
        if stop or it >= cfg.max_iter:                  # the stop: exit and entry from a frozen copy from now on
            print(f"stop after {it} iterations: {'plateau at the smallest rate' if stop else 'max_iter'}")
            phase, left, frozen, peak, t_train = "polish", cfg.polish, params, cfg.polish_lr, time.perf_counter()
    else:
        left -= 1
        if left == 0 and phase == "polish":             # then one ordinary iteration
            phase, left, frozen = "ordinary", cfg.unfreeze, None
        elif left == 0:
            phase = "done"
t_end = time.perf_counter()
print(f"time to convergence {t_end - t_start:.0f} s (training {t_train - t_start:.0f} s, polish "
      f"{t_end - t_train:.0f} s) on {checks.device()}")

# %% [markdown]
# ## The check
#
# The check is the gap between the NN values and the exact MPE, the first of the paper's three accuracy measures
# (`A.criterion_A` below). We evaluate the NN solution on the table, with exact expectations, and average
# $|\hat V - V^*|$ over the long-run distribution $\mu^*$ of firm-periods (one firm in one period) under the exact MPE,
# from 10 paths of 10,000 periods after a burn-in of 1,000 periods:
# $$H(\hat V, V^*; \mu^*) = 100\, \frac{\mathbb{E}_{\mu^*} |\hat V - V^*|}{\mathbb{E}_{\mu^*} |V^*|}.$$
# The tolerance, 0.041 percent, is 1.5 times the largest gap of three runs of the paper's code at every state at
# $\bar N = 4$, with the fit and stop rule of the paper's selection runs (three passes of 1,000 Adam steps per
# iteration). The paper reports this design at $\bar N = 6$, with 16,000 Adam steps per iteration. There the NNs fit
# 177,100 industry states instead of 8,855, and the paper's gap is larger than the gap here.

# %%
exact = data.load_solution(Nbar)                                 # the exact MPE of notebook 00
mu = A.firm_periods(exact)                                       # mu*: firm-periods of 10 paths of 10,000 periods
sol = A.tables(nn.continuation(params, scales), Nbar, par)       # V-hat, x-hat, exit and entry at every state
gap = A.criterion_A(sol, exact, mu, exact_margins=A.stay_values(exact))
checks.report("H(V-hat, V*; mu*), percent", gap["H_V_star"], 0.041, kind="statistical")
print("the paper, every state at Nbar = 6 with 16,000 Adam steps per iteration: 0.037-0.051 percent")

# %% [markdown]
# The figure repeats the figure of notebook 00, here at $\bar N = 4$, with the NN values and investment as circles on
# the exact lines. The third panel shows the gap in percent of the exact value, where the firm does not exit.

# %%
levels = np.arange(1, K + 1)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
for k, style in enumerate(("-", "--", "-.", ":")):
    s = np.zeros((K, K + 1), dtype=np.int64)
    s[np.arange(K), levels] = 1                                  # the firm on each level ...
    s[:, 7] += k                                                 # ... and k rivals on level 7
    i = exact.space.index(s)
    label = "no rivals" if k == 0 else f"{k} rival{'s' if k > 1 else ''} on level 7"
    line, = axes[0].semilogy(levels, exact.V[i, levels], style, lw=2.2, label=label)
    axes[0].semilogy(levels, sol.V[i, levels], "o", mfc="none", color=line.get_color(), ms=7)
    axes[1].plot(levels, exact.x[i, levels], style, lw=2.2, color=line.get_color(), label=label)
    axes[1].plot(levels, sol.x[i, levels], "o", mfc="none", color=line.get_color(), ms=7)
    rel = 100 * np.abs(sol.V[i, levels] - exact.V[i, levels]) / exact.V[i, levels]
    rel[rel == 0] = np.nan                                       # both values equal phi (exit): nothing to plot
    axes[2].semilogy(levels, rel, style + "o", lw=1.8, ms=5, color=line.get_color(), label=label)
names = (r"value (log scale)", r"investment", r"$|\hat V - V^*| / V^*$, percent (log scale)")
market = rf"$M = {par.M:g}$, $\bar N = {Nbar}$"
titles = (f"{market}\nlines: exact MPE; circles: NN", f"{market}\nlines: exact MPE; circles: NN",
          f"{market}\ngap of the NN values")
for ax, name, title in zip(axes, names, titles):
    ax.set(xlabel=r"own quality level $\omega$", ylabel=name, xticks=levels[::2], title=title)
lo, hi = axes[2].get_ylim()
axes[2].set_ylim(lo, hi * (hi / lo) ** 0.4)                      # room for the legend above the gaps
for ax, where, ncol in zip(axes, ("lower right", "upper right", "upper center"), (1, 1, 2)):
    ax.legend(fontsize=10, loc=where, ncol=ncol)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## What's next
#
# Training at every state needs a table of every industry state: 8,855 at $\bar N = 4$, 177,100 at $\bar N = 6$, and
# $1.9 \times 10^9$ at $M = 20$ with $\bar N = 15$. Notebook 03 trains on the states that simulated industries visit,
# plus random states, and samples the expectations.
