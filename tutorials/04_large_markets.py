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
# This is notebook 04 of the tutorial notebooks for Xu and Yang (2026), "Markov Perfect Industry Dynamics with Deep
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
# # 04. Deep learning method III: large markets
#
# A larger market supports more firms. At $M = 20$ the industry has about 10 firms on average and up to 13. The
# conventional method would need the cap $\bar N = 13$, a table of $3.5 \times 10^8$ industry states, and 16 to 17 days
# on 48 CPU threads (extrapolated from timed iterations in the paper). Notebook 03 sampled the training states and the
# expectations, but it still read the profits from a table of every industry state and drew its random training states
# from that table. This notebook removes the table. Profits come from the price game, solved at each state where a
# profit is needed, and half of the random training states are perturbations of simulated ones. We train at $M = 20$
# and at $M = 100$, with the paper's caps $\bar N = 15$ and 55. Up to $M = 15$ the paper sets the cap by the 1-percent
# rule of notebook 03; from $M = 20$ on it uses these larger caps, which no simulated period reaches, and the checks
# below confirm this for each run. Tables at these caps would hold $1.9 \times 10^9$ and $2.1 \times 10^{17}$ industry
# states. The figure at the end compares the times to convergence of the two methods: the conventional method's grows
# about 4.4-fold with each additional firm in the average industry, and the deep learning method's rises little from
# $M = 20$ to $M = 100$.
#
# ## The price game at each state
#
# Firms on one level charge one price, so equation (foc) of notebook 00 has one unknown per level, the markup
# $m_\omega = p_\omega - \mathit{mc}$. As in notebook 00, we iterate $m \leftarrow 1 + \sigma(m)\, m$ from $m = 1$, here
# for a fixed 40 iterations so that the computation has a fixed length, and then take six Newton steps on
# $m (1 - \sigma(m)) - 1 = 0$. The Jacobian of this system is a diagonal matrix plus a matrix of rank one, so each
# Newton step solves it in closed form (the Sherman-Morrison formula). The profit is
# $\pi(\omega, s) = M \sigma_\omega m_\omega$. The $\bar N - n(s)$ missing firms are priced as products on level 0, as
# in the table. The function below is the package's `static_game.profit_jax`. The tests compare it with the package's
# NumPy solver, which notebook 00 checks, at every state vector with $\bar N = 3$ to 6 and at random states with
# $M = 20$ and $\bar N = 15$.

# %%
import math
import os
from dataclasses import replace

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from deepio import accuracy as A, checks, data, dl, expectations as E, nn, training_states as TS

QUICK = os.environ.get("DEEPIO_QUICK") == "1"                    # set by the tests: tiny runs on a CPU
plt.rcParams.update({"font.size": 12, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})
checks.show_hardware()


def profit_jax(own, s, Nbar, par, dtype=jnp.float32, zeta=40, newton=6):
    """pi(own, s) at state vectors (own (...), s (..., K + 1)): zeta fixed-point iterations on the markups from m = 1,
    then newton Newton steps; c counts the products on each level, with the Nbar - n(s) missing firms on level 0."""
    K = par.K
    c = jnp.asarray(s, jnp.int32).astype(dtype)
    n = c[..., 1:].sum(-1)
    c = c.at[..., 0].set(jnp.maximum(Nbar - n, 0.0) if par.phantom else 0.0)           # products on level 0
    q = par.q_scale * jnp.arange(K + 1, dtype=dtype) + par.q_shift                      # quality 3 omega - 7
    w = par.wstar
    a = jnp.where(q <= w, jnp.exp(jnp.minimum(q, w)), math.exp(w) * (2.0 - jnp.exp(w - q))) * math.exp(-par.mc)

    def sigma(m):                                                                       # logit shares at markups m
        e = a * jnp.exp(-m)
        return e / (1.0 + (c * e).sum(-1, keepdims=True))
    m = jax.lax.fori_loop(0, zeta, lambda i, m: 1.0 + sigma(m) * m, jnp.ones(c.shape, dtype))   # m = 1 + sigma m
    for _ in range(newton):                                                             # Newton, Sherman-Morrison
        sg = sigma(m)
        F = m * (1.0 - sg) - 1.0
        g = 1.0 - sg + m * sg
        GF, Ga, b = F / g, m * sg / g, c * sg
        m = m - (GF + Ga * (b * GF).sum(-1, keepdims=True) / (1.0 - (b * Ga).sum(-1, keepdims=True)))
    pi = jnp.where(c > 0, par.M * m * sigma(m), 0.0)
    return jnp.take_along_axis(pi, jnp.asarray(own, jnp.int32)[..., None], axis=-1)[..., 0]

# %% [markdown]
# ## What else changes
#
# Three scales of the NNs change. The counts in the inputs are divided by $\max\{1, \bar N/6\}$, so that they stay
# of order one in large industries. The loss weights of (fit) use $c_0 = 4M$, because values grow with the market. The
# bound on the values, the largest profit in the table over $1 - \beta$ in notebooks 02 and 03, is now the profit of a
# firm alone on the top level over $1 - \beta$, with the $\bar N - 1$ missing firms on level 0.
#
# The random training states change as well. In notebook 03 half of them were drawn uniformly from the table. Here
# half of them perturb the current industries: a copy of an industry has one to three firms moved, one or two firms
# added or removed, or every firm shifted (`training_states.perturb`). The other half are drawn as in notebook 03,
# with a random number of firms spread over the levels or clustered around one level.
#
# The cell below writes out both changes. The runs pass `states_without_table` to `dl.build` in place of the package's
# `training_states.game_states`, and they check that `scales_without_table` gives the scales the package uses.

# %%
def scales_without_table(Nbar, par):
    """The scales of the NNs without a table: the value bound from a firm alone on level K, c0 = 4 M, and the counts
    in the inputs divided by max{1, Nbar / 6}."""
    alone = jnp.zeros(par.K + 1, jnp.int32).at[par.K].set(1)                  # one firm, on the top level
    pi_top = float(profit_jax(par.K, alone, Nbar, par, jnp.float64))          # its profit, from the price game
    return nn.Scales(phi=float(par.phi), Vmax=pi_top / (1.0 - par.beta), M=float(par.M), c0=4.0 * float(par.M),
                     nscale=max(1.0, Nbar / 6.0))


def states_without_table(cfg):
    """Line 2 of Algorithm 2 without a table: `new_states` of notebook 03, with half the random states perturbing
    the current industries and the other half drawn as in notebook 03 without the uniform draws from the table."""
    cs, Nbar, K = cfg.states, cfg.Nbar, cfg.par.K
    n_sim = int(round(cs.frac_sim * cs.n_new))                                # states from the simulated industries
    n_rand = int(round(cs.frac_random * cs.n_new))                            # random states
    n_succ = cs.n_new - n_sim - n_rand                                        # successors of random states
    n_near = int(round(0.5 * n_rand))                                         # random states near the industries

    def new_states(chains, sim_step, key, rng):
        k_adv, k_succ = jax.random.split(key)
        chains, seen = TS.advance(chains, sim_step, k_adv, cs.adv)            # the industries move on
        sim = seen[rng.integers(0, len(seen), n_sim)]                         # states they visit
        rand = np.concatenate([TS.perturb(rng, chains, n_near, Nbar, K),      # near the industries
                               TS.explore(rng, n_rand - n_near, Nbar, K, frac_uniform=0.0)])   # spread or clustered
        succ = np.asarray(sim_step(rand[:n_succ], k_succ), np.int32)          # their successors, one period on
        return chains, np.concatenate([sim, rand, succ])
    return new_states

# %% [markdown]
# The settings of the run follow the paper's design without a table, which differs from the design of notebooks 02 and
# 03 in four ways:
# - each fit takes 3,000 Adam steps at one learning rate, $3 \times 10^{-3}$ for the first 60 iterations and then
#   0.93 times the previous rate in each iteration, down to $10^{-5}$;
# - the training residual is the mean Bellman residual over 512 states of the simulated industries, relative to the
#   largest value, computed every five iterations on these states and 256 perturbed ones, with 256 draws per
#   expectation in two independent sets; at $10^{-5}$ the monitored states are frozen, and the run stops when four
#   residuals in a row are not 5 percent below a reference, the first residual at the floor or the lowest one before
#   the last four;
# - there is no polish;
# - the guard of line 6 of Algorithm 2 is on: an iteration whose fit ends with a loss above ten times the median of the
#   last ten is undone, and the learning rate is halved. In the paper one run at $M = 50$ diverged without it.
#
# ## Two market sizes
#
# Each run passes the price game as the profit function. The checks need no exact MPE, which the conventional method
# cannot compute at these market sizes. First, the Bellman residual $|\mathcal{B}\hat V - \hat V|$ (the second of the
# paper's three accuracy measures, `A.criterion_B` below) on the states the NN industry visits: its long-run
# distribution $\hat\mu$ is drawn by continuing the 1,024 training industries 100 periods and then 200 more, keeping
# every tenth period, and taking 2,048 of these states. Each expectation of $\mathcal{B}\hat V$ averages 1,024
# stratified draws in two independent sets, whose gap gives the sampling noise. The tolerance is 1.5 times the top of
# the paper's range. Second, the number of firms in 64 paths of 10,000 periods after 2,000, each from one firm on the
# entry level, the paper's protocol: its average must lie within 1 percent of the paper's, and the largest count must
# stay below $\bar N$. Each run prints a line every ten iterations, as in notebook 03, and its time to convergence next
# to that of the paper's code on a G4.

# %%
PAPER = data.paper_runtimes()                                   # the paper's times and average numbers of firms
MARKETS = {M: dict(Nbar=Nbar, H_B=H_B, firms=round(PAPER["firms_mean"]["nn"][str(M)], 2),
                   seconds=next(r["seconds"] for r in PAPER["nn_no_table"] if r["M"] == M))
           for M, Nbar, H_B in ((20, 15, (0.036, 0.040)), (100, 55, (0.017, 0.023)))}
SIZES = (dict(burn=10, periods=40, keep_every=5, n=128, draws=64, paths=8, T=200, T_burn=50) if QUICK else
         dict(burn=100, periods=200, keep_every=10, n=2048, draws=1024, paths=64, T=10000, T_burn=2000))


def check_industry(res, run, profit64, paper, key):
    """The Bellman residual on mu-hat and the number of firms of a trained run without a table. mu-hat and the firm
    counts follow the paper's protocols, and every expectation of B V-hat is sampled."""
    par, Nbar, z = run.setup.par, run.setup.Nbar, SIZES
    k_mu, k_pick, k_B, k_firms = jax.random.split(key, 4)
    sim_setup = replace(run.setup, successors_fn=E.Sampled(256))          # entry decided from 256 draws
    sim = TS.simulate(res.params, res.chains, z["periods"], k_mu, run.profit_fn, sim_setup, burn=z["burn"],
                      keep_every=z["keep_every"])
    pool = sim["states"].reshape(-1, par.K + 1).astype(np.int32)
    rng = np.random.default_rng(int(jax.random.randint(k_pick, (), 0, 2 ** 31 - 1)))
    H = pool[rng.choice(len(pool), min(z["n"], len(pool)), replace=False)]   # 2,048 states from mu-hat
    own, state, valid = dl.rows_of(H, Nbar)                                  # every firm of these states
    own, state = own[valid], state[valid]
    B = A.criterion_B(nn.continuation(res.params, run.scales), own, H[state], H[state, own].astype(float),
                      profit64, par, Nbar, enum_max=0, draws=z["draws"], key=k_B)
    firms = TS.simulate(res.params, TS.start(z["paths"], par), z["T"], k_firms, run.profit_fn, sim_setup,
                        burn=z["T_burn"])["firms"]
    lo, hi = paper["H_B"]
    checks.report(f"H(B V-hat, V-hat; mu-hat), percent (sampling noise {B['noise_H']:.4f})", B["H"], 1.5 * hi,
                  kind="statistical")
    print(f"the paper at M = {par.M:g}: {lo:.3f}-{hi:.3f} percent")
    checks.report(f"|average number of firms - {paper['firms']:.2f}| (average {firms.mean():.3f})",
                  abs(firms.mean() - paper["firms"]), round(0.01 * paper["firms"], 2), kind="statistical")
    checks.report(f"largest number of firms in a period (below Nbar = {Nbar})", float(firms.max()), Nbar - 1.0,
                  kind="statistical", fmt=".0f")


live = {}
for M, paper in MARKETS.items():
    cfg = dl.price_game_design(paper["Nbar"], M=M)               # the paper's design without a table
    if QUICK:
        cfg = dl.quick(cfg)                                      # width 32, 64 Adam steps, 3 iterations
    game_profit = lambda own, s: profit_jax(own, s, cfg.Nbar, cfg.par)                  # noqa: E731  float32
    profit64 = lambda own, s: profit_jax(own, s, cfg.Nbar, cfg.par, jnp.float64)  # noqa: E731  for the Bellman residual
    run = dl.build(cfg, profit_fn=game_profit, new_states=states_without_table(cfg))
    sc = scales_without_table(cfg.Nbar, cfg.par)
    print(f"M = {M}, Nbar = {cfg.Nbar}: {math.comb(cfg.Nbar + cfg.par.K, cfg.par.K):.2e} industry states, "
          f"inputs divided by {sc.nscale:.2f}, c0 = {sc.c0:g}, value bound {sc.Vmax:.0f}")
    checks.report("our scales vs the package's, largest relative gap",
                  max(abs(getattr(sc, f) / getattr(run.scales, f) - 1) for f in ("Vmax", "c0", "nscale")), 1e-12)
    res = dl.solve(cfg, run=run, verbose=10)
    live[M] = res.timing["run_s"]
    g = res.timing["guards"]
    print(f"time to convergence {res.timing['run_s']:.0f} s, {res.timing['iterations']} iterations, {g} guard "
          f"event{'' if g == 1 else 's'}, on {checks.device()}; the paper's code on a G4: {paper['seconds']:.0f} s")
    check_industry(res, run, profit64, paper, jax.random.PRNGKey(10_000 + cfg.seed))

# %% [markdown]
# ## Time to convergence
#
# The figure is the paper's runtime figure, from `data/paper_runtimes.json`, with the two runs of this notebook added.
# The paper timed the conventional method on 48 CPU threads and on one thread, and the deep learning method with the
# research code on one G4 GPU of Google Colab (an NVIDIA RTX PRO 6000). The conventional method's times run from
# $\bar N = 1$ and include the state table and the prices. The deep learning method's times run from the first
# iteration to the stop. No time includes the accuracy measures.

# %%
rt = data.paper_runtimes()
fig, ax = plt.subplots(figsize=(9, 6.2))
for runs, style, label in ((rt["conventional"]["threads48"], "o-", "conventional, 48 threads"),
                           (rt["conventional"]["thread1"], "s--", "conventional, one thread")):
    ax.plot([r["M"] for r in runs], [r["seconds"] for r in runs], style, lw=2, ms=6, label=label)
ext, last = rt["extrapolated"], rt["conventional"]["threads48"][-1]
mid = [(r["seconds_low"] * r["seconds_high"]) ** 0.5 for r in ext]
ax.plot([last["M"]] + [r["M"] for r in ext], [last["seconds"]] + mid, ":", color="C0", lw=1.5)
ax.errorbar([r["M"] for r in ext], mid, yerr=[[m - r["seconds_low"] for m, r in zip(mid, ext)],
                                              [r["seconds_high"] - m for m, r in zip(mid, ext)]],
            fmt="o", mfc="white", mew=2, ms=7, capsize=3, color="C0", label="conventional, extrapolated")
for r, m in zip(ext, mid):
    ax.annotate(rf"$\bar N = {r['Nbar']}$", (r["M"], m), xytext=(8, 0), textcoords="offset points", va="center",
                color="C0")
nn_M = [r["M"] for r in rt["nn_table"]] + [r["M"] for r in rt["nn_no_table"]]
nn_s = [np.mean(r["seconds"]) for r in rt["nn_table"]] + [r["seconds"] for r in rt["nn_no_table"]]
ax.plot(nn_M, nn_s, "^-", color="C2", lw=2, ms=7, label="deep learning, the paper's code on a G4")
gpu = jax.devices()[0]
where = ("CPU" if gpu.platform == "cpu" else gpu.device_kind) + (", QUICK, 3 iterations" if QUICK else "")
ax.plot(list(live), list(live.values()), "*", color="C3", mec="black", mew=0.8, ms=17, zorder=5,
        label=f"deep learning, this notebook\non {where}")
ax.set(xscale="log", yscale="log", xlim=(4.5, 120), ylim=(1, 1e7), xlabel="market size $M$",
       ylabel="seconds to convergence", xticks=[5, 10, 15, 20, 30, 50, 100], xticklabels=[5, 10, 15, 20, 30, 50, 100])
ax.minorticks_off()
marks = {60: "1 min", 3600: "1 hour", 86400: "1 day", 604800: "1 week"}
for t in marks:
    ax.axhline(t, color="0.8", lw=0.8, ls=":", zorder=0)
right = ax.secondary_yaxis("right")
right.set_yticks(list(marks), labels=list(marks.values()), color="0.35")
right.tick_params(axis="y", length=0)
right.minorticks_off()
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=10, frameon=False)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## What's next
#
# The quality ladder model has investment, exit and entry in closed form given the two NNs. In models whose policies
# have no closed form, a policy NN represents them, and each iteration also moves it toward the best reply to the
# current values, as in the paper's application to the cement industry.
