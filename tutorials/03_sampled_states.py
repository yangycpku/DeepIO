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
# This is notebook 03 of the tutorial notebooks for Xu and Yang (2026), "Markov Perfect Industry Dynamics with Deep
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
# # 03. Deep learning method II: simulation for states and expectations
#
# Notebook 02 replaced the table update with a regression but still trained at every state and summed every expectation
# exactly. This notebook changes the two remaining lines of Algorithm 2. The training states (line 2) come from
# simulated industries and from random states drawn from the table, and the expectations in the targets (line 4) are
# averages over 64 stratified draws. The cap is $\bar N = 6$, the cap of Pakes and McGuire (1994): the smallest cap at
# which the industry has $\bar N$ firms in fewer than 1 percent of periods, the paper's rule for choosing $\bar N$ at
# each market size up to $M = 15$. These are the settings of the paper's run at $M = 5$ with a table of profits. The
# regression, the stop and the polish are those of notebook 02, and the loop is now imported: `dl.solve` repeats
# `dl.iterate`, whose steps follow the cells of notebook 02.
#
# ## Training states
#
# Each iteration draws 8,192 new training states:
# - half from 1,024 simulated industries, which move four periods under the current NNs (and four more after the fit)
#   and are never restarted, so they visit the states where the industry spends its time;
# - a quarter random industry states, half drawn uniformly from the table and half with a random number of firms,
#   spread at random over the levels or clustered around a random level, which cover states the industry rarely
#   visits;
# - a quarter the successors of these random states, one period on.
#
# A buffer keeps up to 65,536 distinct states from this and earlier iterations. Each fit uses 16,384 states, the new
# ones and others drawn from the buffer, so that the NNs keep fitting states seen before.
#
# ## Sampled expectations
#
# At a state vector $(\omega, s)$ the expectation in (targets) runs over the success counts of the rivals that stay,
# $n_l$ on level $l$, each succeeding with probability $\rho_l$: up to $2^{\bar N - 1} = 32$ combinations at
# $\bar N = 6$, and $2^{14} = 16{,}384$ at $\bar N = 15$. Instead we draw $R = 64$ vectors of success counts. At
# $\bar N = 6$ the exact sum is cheap, but we sample anyway, as the paper's design at $M = 5$ does, so that the check
# against the exact MPE includes the error of sampling, which larger markets need. Draw $r$
# sets the successes on level $l$ to $u_{l,r} = F^{-1}_{n_l, \rho_l}\big((\tau_{l,r} + v_{l,r})/R\big)$, where
# $F_{n, \rho}$ is the binomial distribution function, $\tau_l$ a random permutation of $0, \dots, R - 1$ and $v_{l,r}$
# uniform on $[0, 1)$. Each draw is uniform, so its success counts have the right distribution, and together the $R$
# draws cover the unit interval evenly (stratified draws). The entry outcome $e \in \{0, 1\}$ (whether an entrant
# appears) and the common shock $\zeta$ have four outcomes, which are summed exactly:
# $$W^j(\nu \mid \omega, s) \approx \frac{1}{R} \sum_{r=1}^{R} \sum_{\zeta, e} \Pr(\zeta)\Pr(e)\,
#   \hat V^j\big(\min\{\omega + \nu - \zeta, K\},\ s'_{r,\zeta,e}\big).$$
# The targets are linear in $\hat V^j$, so the average is unbiased, and the regression averages its noise over nearby
# states. A maximum over noisy terms is biased: the training residual, the largest residual at the monitored states,
# rises with the noise, and the entry decision, which compares a sampled value of entry with $\phi^e$, can flip near
# indifference.

# %%
import os
from functools import partial

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from deepio import accuracy as A, checks, conventional as C, data, dl, expectations as E, nn
from deepio.training_states import advance, explore

QUICK = os.environ.get("DEEPIO_QUICK") == "1"                    # set by the tests: a tiny run on a CPU
plt.rcParams.update({"font.size": 12, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})
checks.show_hardware()

cfg = dl.profit_table_design(6)                                  # the paper's design of its row at M = 5
if QUICK:
    cfg = dl.quick(cfg)                                          # width 32, 96 Adam steps, 3 iterations
par, Nbar, cs = cfg.par, cfg.Nbar, cfg.states
n_sim = int(round(cs.frac_sim * cs.n_new))                       # states from the simulated industries
n_rand = int(round(cs.frac_random * cs.n_new))                   # random states
n_succ = cs.n_new - n_sim - n_rand                               # successors of random states
print(f"Nbar = {Nbar}; per iteration {cs.n_new:,} new states ({n_sim:,} visited, {n_rand:,} random, {n_succ:,} "
      f"successors), {cs.fitted:,} fitted; {cfg.draws} stratified draws per expectation")

# %% [markdown]
# The first piece of new code is the function that draws the training states. `sim_step(s, key)` moves a batch of
# states one period under the NN policies of the iteration, and `rng` is the run's NumPy random generator. The package
# wraps the function with the bookkeeping: the industries' start from one firm on the entry level, their burn-in of 20
# periods, the buffer and the fitted subset (`training_states.with_buffer`).

# %%
def new_states(chains, sim_step, key, rng):
    """Line 2 of Algorithm 2: the industries `chains` move cs.adv periods under the current NNs; the iteration's new
    states are n_sim of the states they visit, n_rand random states and the successors of n_succ of them."""
    k_adv, k_succ = jax.random.split(key)
    chains, seen = advance(chains, sim_step, k_adv, cs.adv)              # the industries move on
    sim = seen[rng.integers(0, len(seen), n_sim)]                         # states they visit
    rand = explore(rng, n_rand, Nbar, par.K)                              # random states
    succ = np.asarray(sim_step(rand[:n_succ], k_succ), np.int32)          # their successors, one period on
    return chains, np.concatenate([sim, rand, succ])

# %% [markdown]
# The second piece of new code is the sampled expectation, the equation above at one state vector. In `bellman_one` of
# notebook 01 the sum runs over every combination of the rivals' success counts. Here it runs over $R$ draws. The
# package's version, `expectations.sampled`, works on a batch of state vectors and returns the successor states and
# their weights. With `cfg.draws = 64`, `dl.solve` passes it to `C.bellman` in place of `C.successors`. The cell takes
# the state of notebook 01, two firms on level 5 and one on level 7, for a firm on level 5, with the exact MPE at
# $\bar N = 6$ as the value function and the policies. From the same random numbers, our function and the package's
# give $W(0)$ and $W(1)$ that agree to round-off. The cell also compares our values with the exact sums.

# %%
def sampled_W(key, value_fn, own, s, x_lev, exit_lev, entry_prob, R):
    """W(0) and W(1) at ONE state vector (own, s) from R stratified draws of the rivals' success counts, with the
    entry outcome e and the shock zeta summed exactly: the equation above."""
    K = par.K
    stay = jnp.where(exit_lev, 0, s - (jnp.arange(K + 1) == own))             # rivals that stay, n_l
    rho = jnp.where(stay > 0, par.a * x_lev / (1.0 + par.a * x_lev), 0.0)      # their success probability rho_l
    k_tau, k_v, _ = jax.random.split(key, 3)
    tau = jnp.argsort(jax.random.uniform(k_tau, (K + 1, R), jnp.float32), axis=-1)   # a random permutation per level
    u = (tau + jax.random.uniform(k_v, (K + 1, R), x_lev.dtype)) / R           # stratified uniforms (tau + v) / R
    up = E.binom_icdf(u.T, stay, rho, Nbar - 1)                                 # successes u_{l,r}, (R, K + 1)
    moved = jnp.zeros((R, K + 2), jnp.int32).at[:, :K + 1].add(stay - up).at[:, 1:].add(up)   # after the outcomes
    lam = jnp.where(stay.sum() + 1 < Nbar, entry_prob, 0.0)                     # no entrant at the cap
    W = []
    for nu in (0, 1):                                                           # the firm's own outcome
        total = 0.0
        for e, p_e in ((0, 1.0 - lam), (1, lam)):                               # an entrant on omega^e or not
            for zeta, p_z in ((0, 1.0 - par.delta), (1, par.delta)):            # the common shock
                full = moved.at[:, own + nu].add(1).at[:, par.omega_e].add(e * (lam > 0))
                nxt = full[:, 1:] if zeta else full[:, :K + 1].at[:, K].add(full[:, K + 1])   # zeta: one level down
                nxt = nxt.at[:, 0].set(0)                                       # firms on level 0 leave
                o = jnp.clip(own + nu - zeta, 0, K)                             # the firm's next level
                V = jnp.where(o > 0, value_fn(jnp.full(R, jnp.maximum(o, 1)), nxt), par.phi)   # V(0, .) = phi
                total = total + p_e * p_z * V.mean()
        W.append(total)
    return jnp.stack(W)


exact = data.load_solution(Nbar)                                 # the exact MPE at Nbar = 6
sp = exact.space
s_ex = np.zeros(par.K + 1, dtype=np.int64)
s_ex[[5, 7]] = [2, 1]                                            # two firms on level 5 and one on level 7
i = sp.index(s_ex)
own, s = jnp.asarray(5), jnp.asarray(s_ex, jnp.int32)           # a firm on level 5
x_lev, exit_lev = jnp.asarray(np.nan_to_num(exact.x[i])), jnp.asarray(exact.exit[i])     # the policies at s
entry_prob = jnp.asarray(float(exact.entry[sp.index(np.where(exact.exit[i], 0, s_ex))]))   # at the post-exit state
value_fn = C.table_value_fn(exact.V, Nbar, par.K)
key = jax.random.PRNGKey(cfg.seed)
ours = sampled_W(key, value_fn, own, s, x_lev, exit_lev, entry_prob, cfg.draws)
batch = (value_fn, own[None], s[None], x_lev[None], exit_lev[None], entry_prob[None], 0.0, par, Nbar)   # profit 0
package = C.bellman(*batch, successors=partial(E.sampled, key, draws=cfg.draws))   # what dl.solve calls
package = jnp.stack([package["W0"][0], package["W1"][0]])
every = C.bellman(*batch)                                                           # every combination
every = jnp.stack([every["W0"][0], every["W1"][0]])
checks.report("our sampled W vs the package's, largest relative gap", float(jnp.max(jnp.abs(ours / package - 1))),
              1e-12)
print(f"{'exact sums:':<25}W(0) = {every[0]:.4f}, W(1) = {every[1]:.4f}")
print(f"{f'{cfg.draws} stratified draws:':<25}W(0) = {ours[0]:.4f}, W(1) = {ours[1]:.4f}, gaps "
      f"{100 * abs(ours[0] / every[0] - 1):.2f} and {100 * abs(ours[1] / every[1] - 1):.2f} percent")

# %% [markdown]
# ## The run
#
# Each printed line shows the iteration, the phase, the peak learning rate, the training residual (res), the largest
# change of the values at the monitored states (dV), the loss and the seconds of the iteration.

# %%
res = dl.solve(cfg, new_states=new_states, verbose=10)
t = res.timing
print(f"time to convergence {t['run_s']:.0f} s (training {t['train_s']:.0f} s, polish {t['polish_s']:.0f} s), "
      f"{t['iterations']} iterations, on {checks.device()}")

# %% [markdown]
# ## The check
#
# The NN solution is checked against the exact MPE at $\bar N = 6$ in two ways. The first is the value gap of notebook
# 02 on the states the industry visits under the exact MPE. Its tolerance, 0.2 percent, is the largest gap the paper
# reports with sampled training states (at $M = 5$ to 15). The paper's two runs of this design gave 0.060 and 0.077
# percent. Float32 results depend on the GPU and on the order of its sums, so runs with the same seed differ: five runs
# of this design with seed 0 on G4, A100 and L4 GPUs gave 0.072 to 0.112 percent. The second check simulates the
# industry under the NN policies and under the exact MPE with the same random numbers, 10 paths of 10,000 periods each
# after a burn-in of 1,000 periods, and compares the shares of periods with $n$ firms. Its tolerance is 0.7 percentage
# points, the largest gap in 27 runs of the paper's code, where one exit decision near indifference flipped. The exact
# shares differ a little from those of notebook 00, which come from other random numbers.

# %%
mu = A.firm_periods(exact)                                       # mu*: firm-periods of 10 paths of 10,000 periods
sol = A.tables(nn.continuation(res.params, dl.scales_from_table(Nbar, par)), Nbar, par)    # the NN on the table
gap = A.criterion_A(sol, exact, mu, exact_margins=A.stay_values(exact))
checks.report("H(V-hat, V*; mu*), percent", gap["H_V_star"], 0.2, kind="statistical")
print("the paper at M = 5, Nbar = 6, with a table of profits: 0.060-0.077 percent")
sh = A.shares(sol, exact, **(dict(T=500, paths=2, burn=100) if QUICK else {}))    # the same random numbers
checks.report("largest gap of the shares of periods with n firms, points", sh["max_gap"], 0.7, kind="statistical")
firms = {k: sum(n * v for n, v in sh[k].items()) / 100 for k in ("nn", "exact")}
print(f"average number of firms: NN {firms['nn']:.3f}, exact {firms['exact']:.3f}, a gap of "
      f"{100 * abs(firms['nn'] / firms['exact'] - 1):.2f} percent (the paper: within 0.14 percent at M = 5 to 13)")

# %%
n = np.arange(1, Nbar + 1)
fig, ax = plt.subplots(figsize=(7.5, 4.3))
ax.bar(n - 0.2, [sh["exact"].get(k, 0.0) for k in n], width=0.4, label="exact MPE")
ax.bar(n + 0.2, [sh["nn"].get(k, 0.0) for k in n], width=0.4, label="NN")
ax.set(xlabel="number of firms at the start of a period", ylabel="percent of periods", xticks=n,
       title=r"$M = 5$, $\bar N = 6$: 10 paths of 10,000 periods, same random numbers")
ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## What's next
#
# The profits still come from a table of every industry state, and so do the random training states. At $M = 20$, with
# $\bar N = 15$, the table would hold $1.9 \times 10^9$ states. Notebook 04 removes it.
