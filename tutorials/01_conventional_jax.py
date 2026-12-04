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
# **Running on Colab?** Run the setup cell below to clone the repository and install the `deepio` package, after
# storing a read-only GitHub token as the Colab secret `GH_TOKEN` (key icon in the left bar) while the repository is
# private. A CPU runtime is enough, and a GPU runtime adds the cap $\bar N = 6$ in Exercise 2.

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
    result = subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", ref, url, target], env=env,
                            capture_output=True, text=True)
    message = result.stderr
    for secret in secrets:
        message = message.replace(secret, "***")
    token = auth = env = secrets = None                # drop the secrets before an error can show the local variables
    if result.returncode:
        shutil.rmtree(target, ignore_errors=True)
        raise RuntimeError("git clone failed: " + message)


if "google.colab" in sys.modules:
    REPO = "/content/DeepIO"
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "")
                               + " --xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false").strip()
    if not os.path.isdir(REPO):
        clone_repository(REPO)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", REPO], check=True)
    sys.path.insert(0, REPO)                           # import deepio from the clone in this running kernel

# %% [markdown]
# # 01. The conventional method in JAX, and its cost
#
# This notebook runs the conventional method of notebook 00 in JAX, a library with the functions of NumPy that
# compiles array code for the CPU or a GPU. In JAX we write the Bellman step for one state vector and apply it to
# every state vector at once. The step takes the value function as an argument: here the argument reads the table,
# and in notebook 02 it calls neural networks (NNs). We then measure how the time to convergence grows with the cap
# $\bar N$, the largest number of firms.
#
# ## The Bellman step
#
# The model and its notation are those of notebook 00. At a state vector $(\omega_i, s)$, the step sums next
# period's values over the successors to get the continuation values
# $$W(\nu \mid \omega_i, s) = \sum_{\zeta \in \{0, 1\}} \delta^{\zeta} (1 - \delta)^{1 - \zeta} \sum_{u}
#   \Big[\prod_{l=1}^{K} \binom{n_l}{u_l} \rho_l^{u_l} (1 - \rho_l)^{n_l - u_l}\Big]\,
#   V\big(\min\{\omega_i + \nu - \zeta, K\},\ s'\big), \tag{W}$$
# sets the investment, with $x = 0$ if $\Delta W < 0$,
# $$x(\omega_i, s) = \max\Big\{0,\ \frac{1}{a}\Big(\sqrt{\beta a\, \Delta W(\omega_i, s)} - 1\Big)\Big\}, \tag{x}$$
# and returns the value of staying, the second term of
# $$V(\omega_i, s) = \max\Big\{\phi,\ \pi(\omega_i, s) + \max_{x \ge 0}\big[-x + \beta\big(W(0 \mid \omega_i, s) +
#   \rho(x)\, \Delta W(\omega_i, s)\big)\big]\Big\}. \tag{bellman}$$
#
# The package's `C.successors` lists the terms of (W): next period's own level and industry state $s'$ for $\nu = 0, 1$,
# and the probability of each term, which combines the rivals' successes $u$, the shock $\zeta$ and the entry outcome.
# JAX compiles for fixed array shapes, so every state vector gets the same number of terms, and the terms that do not
# exist get probability zero. The value function `value_fn(own, s)` is an argument. Here it reads $V$ from the table, in
# the row of $s$ that `St.rank` computes in JAX.

# %%
import os
import time

import jax

# float64: values reach about 180, and near 180 float32 numbers lie further apart than the tolerance 1e-5
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from deepio import checks, conventional as C, data, params as P, states as St

QUICK = os.environ.get("DEEPIO_QUICK") == "1"     # set by the tests: the cap loop stops at Nbar = 4
ON_GPU = jax.default_backend() == "gpu"            # Exercise 2 runs Nbar = 6 only on a GPU
plt.rcParams.update({"font.size": 12, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})
par = P.params()
K = par.K
checks.show_hardware()


# %%
def bellman_one(value_fn, own, s, x_lev, exit_lev, entry_prob, profit, Nbar):
    """The value of staying and the investment at ONE state vector (own, s), equations (W), (x) and (bellman).
    x_lev, exit_lev (K + 1,): the rivals' investment and exit by level at s; entry_prob: the entry decision at the
    post-exit state; value_fn(omega', s'): next period's value at arrays of own levels and states."""
    # C.successors works on a batch of state vectors, so we pass a batch of one ([None]) and take its element ([0])
    own_next, s_next, prob = (a[0] for a in C.successors(own[None], s[None], x_lev[None], exit_lev[None],
                                                         entry_prob[None], par, Nbar))
    V_next = jnp.where(own_next > 0, value_fn(jnp.maximum(own_next, 1), s_next), par.phi)    # V(0, .) = phi
    W0, W1 = prob @ V_next                                                                   # (W)
    x = jnp.maximum(0.0, (jnp.sqrt(par.beta * par.a * jnp.maximum(W1 - W0, 0.0)) - 1.0) / par.a)   # (x)
    rho = par.a * x / (1.0 + par.a * x)
    return profit - x + par.beta * (W0 + rho * (W1 - W0)), x                                 # (bellman)


def table_value_fn(V, Nbar):
    """value_fn of a table: V(omega', s') = V[row of s', omega']."""
    rank_table = jnp.asarray(St.state_space(Nbar, K).T)      # the code table with which St.rank finds the row of s
    return lambda own, s: V[St.rank(s, rank_table, jnp), own]     # jnp: St.rank computes in JAX

# %% [markdown]
# We run the step at an example state, two firms on level 5 and one on level 7, for a firm on level 5. The cell prints
# the shapes of the arrays that `C.successors` returns. The value function is called on these arrays, with own levels
# of at least 1, and in notebook 02 an NN takes arrays of the same form. With the exact MPE as the value function and
# the policies, the step returns the firm's value and investment.

# %%
Nbar = 4
sp = St.state_space(Nbar, K)
exact4 = data.load_solution(Nbar)                        # the shipped exact MPE at Nbar = 4
tab4 = C.make_table(Nbar, par)                           # profits, and the successor index of the NumPy sweep
s_ex = np.zeros(K + 1, dtype=np.int64)
s_ex[[5, 7]] = [2, 1]                                    # two firms on level 5 and one on level 7
i = sp.index(s_ex)
own, s = jnp.asarray(5), jnp.asarray(s_ex, jnp.int32)    # a firm on level 5
x_lev, exit_lev = jnp.asarray(np.nan_to_num(exact4.x[i])), jnp.asarray(exact4.exit[i])    # the policies at s
entry_prob = jnp.asarray(float(exact4.entry[sp.index(np.where(exact4.exit[i], 0, s_ex))]))   # at the post-exit state
profit = tab4.profit[i, 5]
own_next, s_next, prob = (a[0] for a in C.successors(own[None], s[None], x_lev[None], exit_lev[None],
                                                     entry_prob[None], par, Nbar))
print(f"C.successors: own_next {own_next.shape}, s_next {s_next.shape}, prob {prob.shape}; "
      f"{int((prob > 0).sum())} terms have positive probability, summing to {float(prob.sum()):.6f}")
value_fn = table_value_fn(jnp.asarray(exact4.V), Nbar)
v, x = bellman_one(value_fn, own, s, x_lev, exit_lev, entry_prob, profit, Nbar)
print(f"the Bellman step: value of staying {float(v):.6f}, investment {float(x):.6f}")
print(f"the exact MPE:    V(5, s) = {exact4.V[i, 5]:.6f}, x(5, s) = {exact4.x[i, 5]:.6f}")

# %% [markdown]
# ## A sweep
#
# A sweep sets entry, applies the step at every state vector and then sets exit, as in notebook 00, all from the values
# and policies of the previous sweep. `jax.vmap(f)` turns the function `f` of one state vector into a function of a
# batch of state vectors, so apart from the batch of one inside `bellman_one` we never write the batch dimension.
# `jax.jit` compiles the whole sweep into one program for the device at hand: the first call traces and compiles, and
# later calls run the program. JAX arrays cannot be changed in place: `a.at[i].set(v)` returns a copy of `a` with
# `a[i] = v`. Entry and exit come from the package: `C.entry_value` and `C.exit_cascade` are the batched JAX forms of
# `entry_value` and `exit_decisions` in notebook 00, and `C.entry_value` takes the value function as an argument.

# %%
def make_sweep(Nbar, profit):
    """One sweep at cap Nbar, compiled: (V, x, chi) of the previous sweep -> (V, x, chi, lambda) of this one."""
    sp = St.state_space(Nbar, K)
    rank_table, s_all, occupied = jnp.asarray(sp.T), jnp.asarray(sp.s, jnp.int32), jnp.asarray(sp.occupied)
    rows, own = jnp.asarray(sp.row_state), jnp.asarray(sp.row_level)         # every state vector (omega, s)
    room = jnp.asarray(np.nonzero(sp.n < Nbar)[0])                            # post-exit states with n < Nbar
    profit = jnp.asarray(profit)

    @jax.jit
    def sweep(V, x, chi):
        value_fn = table_value_fn(V, Nbar)
        x = jnp.where(occupied, x, 0.0)            # 0, not NaN, on empty levels: NaN times a zero probability is NaN
        # 1. entry at every post-exit state with room, equations (Ve) and (lambda)
        Ve = C.entry_value(value_fn, s_all[room], x[room], par, Nbar)
        lam = jnp.zeros(sp.S, bool).at[room].set(Ve >= par.phi_e)
        # 2. the Bellman step at every state vector; entry is read at the post-exit state of the policies
        s = s_all[rows]
        entry_prob = lam[St.rank(jnp.where(chi[rows], 0, s), rank_table, jnp)].astype(float)
        # vmap maps over the arrays; value_fn and Nbar stay fixed
        step = jax.vmap(lambda o, st, xl, el, ep, pr: bellman_one(value_fn, o, st, xl, el, ep, pr, Nbar))
        v, x_new = step(own, s, x[rows], chi[rows], entry_prob, profit[rows, own])
        # 3. exit, equation (chi), in the exit order of notebook 00, and V = max{phi, value of staying}
        v_stay = jnp.full(V.shape, jnp.nan).at[rows, own].set(v)
        chi_new = C.exit_cascade(v_stay, occupied, par.phi, jnp)
        V_new = jnp.where(chi_new, par.phi, v_stay).at[:, 0].set(par.phi)
        x_new = jnp.full(V.shape, jnp.nan).at[rows, own].set(x_new)
        return V_new, jnp.where(chi_new, 0.0, x_new), chi_new, lam
    return sweep

# %% [markdown]
# ## The check
#
# Notebook 00 checked its sweep against the package's NumPy sweep. From the shipped exact MPE at $\bar N = 4$, our JAX
# sweep must give the same NumPy sweep to round-off, with every exit and entry decision equal. The cell also times the
# first call, which compiles, and the second.

# %%
sweep4 = make_sweep(Nbar, tab4.profit)
tables = [jnp.asarray(a) for a in (exact4.V, exact4.x, exact4.exit)]
for call in ("first call (trace, compile, run)", "second call (run)"):
    t = time.perf_counter()
    ours = jax.block_until_ready(sweep4(*tables))       # JAX runs asynchronously: wait for the result to time it
    print(f"{call}: {time.perf_counter() - t:.2f} s")
ours = [np.asarray(a) for a in ours]
ref = C.sweep_numpy(exact4.V, exact4.x, exact4.exit, tab4)
gap = max(np.nanmax(np.abs(ours[0] - ref[0])), np.nanmax(np.abs(ours[1] - ref[1]))) / np.nanmax(np.abs(ref[0]))
checks.report("JAX vs NumPy sweep at Nbar = 4, sup of |dV| and |dx| / max |V|", gap, checks.TOL_SAME_SWEEP)
assert np.array_equal(ours[2], ref[2]) and np.array_equal(ours[3], ref[3]), "exit or entry decisions differ"
print(f"every exit and entry decision agrees ({int(ref[2].sum()):,} exits, {int(ref[3].sum()):,} entries)")

# %% [markdown]
# ## The cap loop and its cost
#
# The cap loop of notebook 00 solves $\bar N = 1, 2, \dots$ in turn, each cap from the solution with one firm fewer. We
# run it in JAX with the package's `C.solve_caps(..., backend="jax")`. Its sweep does what ours does, with one shortcut
# that only a table allows: it lists the successor states of every state vector and their rows once per cap, so that
# each sweep only recomputes their probabilities. (`tests/test_conventional.py` checks that the shortcut does not change
# the sweep.) For each cap we record the setup (the profit table, the successor index and the starting values), the
# compilation of the sweep and the sweeps. Each cap starts from the previous one, so the time to convergence at $\bar N$
# adds up the caps from 1 to $\bar N$.

# %%
C.successor_table.cache_clear()                          # build every successor index anew, so that it is timed
caps = C.solve_caps(4 if QUICK else 5, par, backend="jax")
seconds = np.cumsum([c.info["setup_s"] + c.info["compile_s"] + c.info["solve_s"] for c in caps])
for c, t in zip(caps, seconds):
    i = c.info
    print(f"Nbar = {c.Nbar}: {c.space.S:6,} states, {i['sweeps']:3d} sweeps; setup {i['setup_s']:5.2f} s, compile "
          f"{i['compile_s']:.2f} s, sweeps {i['solve_s']:5.2f} s; time to convergence {t:5.1f} s")

# %% [markdown]
# The step from $\bar N$ to $\bar N + 1$ multiplies the number of industry states by $(\bar N + 1 + K)/(\bar N + 1)$,
# about 5 near $\bar N = 4$, and doubles the number of terms of (W) at each state vector. Up to $\bar N = 3$ the caps
# cost little, mostly the compilation and the fixed cost of each call. From $\bar N = 4$ on, the setup and the sweeps
# take over, and the time to convergence grows with the size of the table. At $\bar N = 10$ the table would have 20
# million rows, and at $\bar N = 20$ about $7 \times 10^{10}$.

# %%
def plot_cost(caps, seconds):
    """Time to convergence of the cap loop against Nbar, with the number of industry states at each point."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.semilogy([c.Nbar for c in caps], seconds, "o-", lw=2.2, ms=7)
    ax.margins(y=0.2)
    for c, t in zip(caps, seconds):
        ax.annotate(f"{c.space.S:,} states", (c.Nbar, t), xytext=(-8, 8), textcoords="offset points", ha="right")
    ax.set(xlabel=r"cap $\bar N$ (maximum number of firms)", ylabel="seconds (log scale)",
           xticks=[c.Nbar for c in caps], xlim=(0.2, caps[-1].Nbar + 0.3),
           title=f"Time to convergence of the cap loop\n{checks.device()}")
    plt.tight_layout()
    plt.show()


plot_cost(caps, seconds)

# %% [markdown]
# ## What's next
#
# The cost grows with the number of states and with the number of successors of each state vector. Notebook 02
# replaces the value table with NNs, which also give the policies through (x) and (chi), still on every state at
# $\bar N = 4$. Notebook 03 then trains on the states the industry visits and samples the successors.
#
# ## Exercises
#
# 1. **A value function that is not a table.** Pass `bellman_one` a closed-form function of the own level and the
#    number of firms, for example $V(\omega, s) = \phi + \omega^2 / n(s)$, and run one step at the example state.
#    Notebook 02 does the same with NNs. Through which quantity does the value function set the investment?
# 2. **$\bar N = 6$ on a GPU.** On a Colab GPU runtime, continue the cap loop to $\bar N = 6$, the cap of Pakes and
#    McGuire (1994), and add the point to the figure. How does the time at $\bar N = 6$ split between the setup, the
#    compilation and the sweeps?
#
# Worked solutions follow. Try the exercises first.

# %% [markdown]
# ---
# ## Worked solutions
#
# **Exercise 1.** Only the argument changes: the step evaluates the closed form at the successors instead of reading
# the table. By (x), the investment depends on the value function only through $\Delta W = W(1) - W(0)$, the expected
# gain from one more level. At the example state the closed form gives a smaller gain than the exact MPE, so the firm
# invests less.

# %% tags=["solution"] jupyter={"source_hidden": true} cellView="form"
#@title Worked solution (double-click to show the code)
closed_form = lambda own, s: par.phi + own ** 2 / s.sum(-1)        # phi + omega^2 / n(s)
for name, fn in (("exact MPE (table)", value_fn), ("phi + omega^2 / n(s)", closed_form)):
    W0, W1 = prob @ jnp.where(own_next > 0, fn(jnp.maximum(own_next, 1), s_next), par.phi)    # (W), as in bellman_one
    v, x = bellman_one(fn, own, s, x_lev, exit_lev, entry_prob, profit, Nbar)
    print(f"{name:21s}: W(0) = {float(W0):6.3f}, W(1) = {float(W1):6.3f}, DeltaW = {float(W1 - W0):6.3f}, "
          f"investment {float(x):.3f}, value of staying {float(v):.3f}")

# %% [markdown]
# **Exercise 2.** The cap loop continues from the last cap with `C.solve`. The setup builds the profit table and the
# successor index in NumPy on the CPU, whatever the device, while the sweeps run on the GPU. At $\bar N = 6$ the index
# lists the successors of 807,576 state vectors. On an NVIDIA L4 GPU the setup takes most of the time.

# %% tags=["solution"] jupyter={"source_hidden": true} cellView="form"
#@title Worked solution (double-click to show the code)
if ON_GPU:
    while caps[-1].Nbar < 6:                             # continue the cap loop from the last cap
        caps.append(C.solve(caps[-1].Nbar + 1, par, start=caps[-1], backend="jax"))
    seconds = np.cumsum([c.info["setup_s"] + c.info["compile_s"] + c.info["solve_s"] for c in caps])
    i = caps[-1].info
    print(f"Nbar = 6 on {checks.device()}: setup {i['setup_s']:.1f} s, compile {i['compile_s']:.1f} s, "
          f"{i['sweeps']} sweeps {i['solve_s']:.1f} s; time to convergence {seconds[-1]:.0f} s")
    gap = checks.compare(caps[-1], data.load_solution(6))["V_abs"]
    print(f"sup |V - V_ref| against the shipped MPE: {gap:.1e} (the cap loop stops at a change of {P.TOL:g})")
    plot_cost(caps, seconds)
else:
    print("No GPU here. On a GPU runtime this cell continues the cap loop to Nbar = 6 (177,100 states), prints the "
          "setup, compilation and sweep times of that cap, and redraws the figure with the new point.")
