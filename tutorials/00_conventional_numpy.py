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
# **Running on Colab?** Run the setup cell below to clone the repository and install the `deepio` package. While the
# repository is private, store a read-only GitHub token as the Colab secret `GH_TOKEN` (key icon in the left bar) and
# give this notebook access to it.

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
# # 00. The quality ladder model and the conventional method, in NumPy
#
# This notebook computes a Markov perfect equilibrium (MPE) of the Pakes and McGuire (1994) quality ladder model with
# the conventional method, value function iteration on a table over every state vector. We start simple, and every
# later notebook extends this one: 01 runs the same method in JAX, and 02 to 04 replace the table with neural networks
# (NNs). This solution is the ground truth they are checked against.
#
# ## The model
#
# Firms discount profits by $\beta$. Each incumbent sells one product of quality level $\omega_i \in \{1, \dots, K\}$.
# The industry state $s = (s_1, \dots, s_K)$ counts the incumbents on each level, at most the cap $\bar N$ in total,
# and firm $i$'s state vector is $(\omega_i, s)$.
#
# **Product market.** Logit demand from $M$ consumers, who each buy one product or the outside good, gives firm $i$
# the share $\sigma_i(p) = e^{g(\omega_i) - p_i} / \big(1 + \sum_{j} e^{g(\omega_j) - p_j}\big)$, where $g$ is the
# utility of quality. With marginal cost $\mathit{mc}$, the Bertrand-Nash prices solve
# $$p_i - \mathit{mc} = \frac{1}{1 - \sigma_i(p)}, \qquad i = 1, \dots, n(s), \tag{foc}$$
# and a firm on level $\omega_i$ earns
# $$\pi(\omega_i, s) = M\, \sigma_i(p)\, (p_i - \mathit{mc}). \tag{profit}$$
#
# **Investment and the common shock.** An incumbent that invests $x \ge 0$ moves one level up ($\nu_i = 1$),
# independently of other firms, with probability
# $$\rho(x) = \frac{a x}{1 + a x}. \tag{rho}$$
# With probability $\delta$ the outside good improves ($\zeta = 1$), and every firm moves one level down:
# $$\omega_i' = \min\{\omega_i + \nu_i - \zeta,\ K\}. \tag{motion}$$
# A firm that falls to level 0 leaves with the scrap value $\phi$.
#
# **Timing.** Each period the incumbents first decide whether to exit, which pays $\phi$. A potential entrant then
# observes the post-exit state $s^x$ and, if fewer than $\bar N$ firms remain, can pay $\phi^e$ to start next period
# on level $\omega^e - \zeta$. The incumbents that stay earn $\pi(\omega_i, s)$ and invest.
#
# **Equilibrium.** When rivals and the entrant follow the strategy $\alpha = (x, \chi, \lambda)$ (investment, exit,
# entry), an incumbent's value before its exit decision solves
# $$V(\omega_i, s) = \max\Big\{\phi,\ \pi(\omega_i, s) + \max_{x \ge 0}\big[-x + \beta\big(W(0 \mid \omega_i, s) +
#   \rho(x)\, \Delta W(\omega_i, s)\big)\big]\Big\}, \tag{bellman}$$
# where $W(\nu \mid \omega_i, s)$ is the continuation value after the firm's own outcome $\nu$ and
# $\Delta W = W(1 \mid \cdot) - W(0 \mid \cdot)$. If the firm stays, $n_l = (1 - \chi(l, s))(s_l - \mathbf{1}\{l =
# \omega_i\})$ of its rivals on level $l$ stay, each succeeds with probability $\rho_l = \rho(x(l, s))$, and
# $$W(\nu \mid \omega_i, s) = \sum_{\zeta \in \{0, 1\}} \delta^{\zeta} (1 - \delta)^{1 - \zeta} \sum_{u}
#   \Big[\prod_{l=1}^{K} \binom{n_l}{u_l} \rho_l^{u_l} (1 - \rho_l)^{n_l - u_l}\Big]\,
#   V\big(\min\{\omega_i + \nu - \zeta, K\},\ s'\big), \tag{W}$$
# where $u_l \le n_l$ counts their successes. The successor state $s'$ moves every firm by (motion), drops those on
# level 0, where $V(0, \cdot) = \phi$, and adds an entrant on level $\omega^e - \zeta$ if $\lambda(\tilde s^x) = 1$,
# with $\tilde s^x$ the firm and the rivals that stay.
#
# The first-order condition $\beta a\, \Delta W = (1 + a x)^2$ gives the investment, with $x = 0$ if $\Delta W < 0$,
# and the firm exits when staying is worth at most $\phi$:
# $$x(\omega_i, s) = \max\Big\{0,\ \frac{1}{a}\Big(\sqrt{\beta a\, \Delta W(\omega_i, s)} - 1\Big)\Big\}, \tag{x}$$
# $$\chi(\omega_i, s) = \mathbf{1}\Big\{\pi(\omega_i, s) - x(\omega_i, s) + \beta\big[W(0 \mid \omega_i, s) +
#   \rho(x(\omega_i, s))\, \Delta W(\omega_i, s)\big] \le \phi\Big\}. \tag{chi}$$
# The entrant does not invest in its first period, and enters if entry is worth its cost and fewer than $\bar N$ firms
# remain:
# $$V^e(s^x) = \beta\, \mathbb{E}\big[V(\omega^e - \zeta,\ s'^{e}) \mid s^x\big], \tag{Ve}$$
# $$\lambda(s^x) = \mathbf{1}\{V^e(s^x) \ge \phi^e \text{ and } n(s^x) < \bar N\}. \tag{lambda}$$
# In (Ve) the incumbents invest $x(l, s^x)$, and $s'^{e}$ includes the entrant. A symmetric MPE is a pair
# $(V, \alpha)$ that satisfies (bellman) to (chi) at every state vector and (Ve) and (lambda) at every post-exit state.
#
# Quality levels follow the numbering of the Pakes-Gowrisankaran-McGuire (1993) package, one above that of Pakes
# and McGuire (1994): the entry level is $\omega^e = 5$, and $g(\omega) = 3\omega - 7$ up to level 6 and
# $12 + \ln(2 - e^{19 - 3\omega})$ above.

# %%
import os
import time
from itertools import product
from math import comb

import matplotlib.pyplot as plt
import numpy as np

from deepio import checks, conventional as C, data, params as P, simulate, states as St

QUICK = os.environ.get("DEEPIO_QUICK") == "1"     # set by the tests: shorter simulations
RUN_EXPENSIVE = False                              # True: solve Nbar = 5 and 6 here (about 15 minutes on an M1 Max)
plt.rcParams.update({"font.size": 12, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})
par = P.params()
checks.show_hardware()
print(par)

# %% [markdown]
# ## The state table
#
# Firms are anonymous, so a firm's value depends on its rivals only through their counts. The table needs one row
# per count vector, $\binom{\bar N + K}{K}$ rows, not one per ordered list of $\bar N$ levels (0 for a missing firm),
# $(K + 1)^{\bar N}$.

# %%
Nbar = 4
sp = St.state_space(Nbar, par.K)   # row i = sp.index(s) holds the state s = sp.s[i], with s[l] firms on level l
# a table such as V has one row per state: V[i, omega] belongs to a firm on level omega (NaN if none, phi in column 0)
print(f"Nbar = {Nbar}: {(par.K + 1) ** Nbar:,} ordered profiles, {sp.S:,} industry states "
      f"(C(Nbar + K, K) = {comb(Nbar + par.K, par.K):,}), {sp.R:,} state vectors (omega, s)")

# %% [markdown]
# ## The price game
#
# Profits enter the dynamic game only through $\pi(\omega, s)$, computed once per state. Firms on one level charge
# one price, so we iterate (foc), rearranged as $m \leftarrow 1 + \sigma(m)\, m$, on one markup
# $m_\omega = p_\omega - \mathit{mc}$ per level. As in the package (`par.phantom`), the $\bar N - n(s)$ missing firms
# are priced as products on level 0, which moves profits by less than $10^{-4}$.

# %%
def exp_g(omega, par):
    """e^{g(omega)}: e^q with q = 3 omega - 7 up to the kink w* = 12, e^{w*} (2 - e^{w* - q}) above."""
    q = par.q_scale * np.asarray(omega, dtype=float) + par.q_shift
    return np.where(q <= par.wstar, np.exp(np.minimum(q, par.wstar)), np.exp(par.wstar) * (2.0 - np.exp(par.wstar - q)))


def nash_markups(s, Nbar, par):
    """Bertrand-Nash markups m_omega = p_omega - mc and shares sigma_omega at one industry state s, equation (foc)."""
    weight = s.astype(float)                             # number of products on each level
    weight[0] = Nbar - s[1:].sum() if par.phantom else 0.0   # the Nbar - n(s) missing firms, on level 0
    c = np.where(weight > 0, exp_g(np.arange(par.K + 1), par) * np.exp(-par.mc), 0.0)
    m = np.ones(par.K + 1)
    for _ in range(P.PRICE_MAXIT):
        e = c * np.exp(-m)
        sigma = e / (1.0 + weight @ e)                   # logit shares at the markups m
        m, m_old = 1.0 + sigma * m, m                    # (foc): m = 1 / (1 - sigma), i.e. m = 1 + sigma m
        if np.max(np.abs(m - m_old)) < P.PRICE_TOL:
            break
    return m, sigma


def profits(s, Nbar, par):
    """pi(omega, s) of a firm on each level of state s, equation (profit); NaN on levels without a firm."""
    m, sigma = nash_markups(s, Nbar, par)
    return np.where(s > 0, par.M * sigma * m, np.nan)


profit_ours = np.array([profits(s, Nbar, par) for s in sp.s.astype(np.int64)])    # every state at Nbar = 4

# %% [markdown]
# ## One sweep of the conventional method
#
# A sweep computes at every state vector the best reply to the policies and values of the previous sweep, in three
# steps:
#
# 1. **Entry.** $V^e$ by (Ve) and $\lambda$ by (lambda) at every post-exit state with room.
# 2. **Investment.** $W(0 \mid \omega, s)$ and $W(1 \mid \omega, s)$ by (W), $x$ by (x), and the value of staying, the
#    second term in (bellman).
# 3. **Exit.** $\chi$ by (chi), and $V = \max\{\phi, \text{value of staying}\}$.
#
# We follow two rules of the Pakes-Gowrisankaran-McGuire package, which do not change the MPE at $M = 5$. A firm
# exits if staying is worth at most $\phi$ on its level or on any higher level (`exit_decisions`). Entry is read at
# the post-exit state of the policies, which leaves the firm out if its policy is to exit (`continuation_values`).
# The package updates the firms of a state from the top level down, and our sweep updates them all at once. The check
# of the fixed point shows that both orders reach the shipped MPE.

# %%
def rho_of(x, par):
    """Success probability rho(x) = a x / (1 + a x), equation (rho)."""
    return par.a * x / (1.0 + par.a * x)


def invest(dW, par):
    """Investment x = max{0, (sqrt(beta a DeltaW) - 1) / a}, equation (x); x = 0 if DeltaW < 0."""
    return np.maximum(0.0, (np.sqrt(par.beta * par.a * np.maximum(dW, 0.0)) - 1.0) / par.a)


def rival_outcomes(n, rho):
    """Every vector u of success counts of the rivals n (u_l = 0..n_l on each level) with its probability
    prod_l C(n_l, u_l) rho_l^u_l (1 - rho_l)^(n_l - u_l), the bracket of equation (W)."""
    levels = np.nonzero(n)[0]
    for counts in product(*(range(n[l] + 1) for l in levels)):
        prob = 1.0
        for l, u_l in zip(levels, counts):
            prob *= comb(int(n[l]), u_l) * rho[l] ** u_l * (1.0 - rho[l]) ** (n[l] - u_l)
        yield dict(zip(levels, counts)), prob


def next_state(n, u, own_level, entrant, zeta, par):
    """Next period's industry state s': the rivals n move up by their successes u, the own firm sits on own_level
    (None if there is no own firm), an entrant sits on omega^e, and then the common shock moves every firm down one
    level. Firms that reach level 0 leave; a firm on K that succeeds stays on K, equation (motion)."""
    pre = np.zeros(par.K + 2, dtype=np.int64)            # counts on levels 0..K+1 before the shock
    for l in np.nonzero(n)[0]:
        pre[l] += n[l] - u[l]
        pre[l + 1] += u[l]
    if own_level is not None:
        pre[own_level] += 1
    pre[par.omega_e] += entrant
    if zeta:
        s_next = pre[1:].copy()                          # every firm moves down one level
    else:
        s_next = pre[:-1].copy()
        s_next[-1] += pre[-1]                            # min{omega + nu, K}
    s_next[0] = 0                                        # level 0: the firm has left
    return s_next


def continuation_values(omega, i, V, x, chi, lam, sp, par):
    """W(0 | omega, s) and W(1 | omega, s) of a firm on level omega at the state with index i, equation (W)."""
    s = sp.s[i].astype(np.int64)
    s_post = np.where(chi[i], 0, s)                      # post-exit state of the policies
    n = s_post.copy()                                    # rivals that stay: n_l = (1 - chi(l, s)) (s_l - 1{l = omega})
    if not chi[i, omega]:
        n[omega] -= 1
    room = n.sum() + 1 < sp.Nbar                         # can an entrant join the firm and its rivals?
    p_entry = float(lam[sp.index(s_post)]) if room else 0.0      # entry read at s_post, the package's rule
    rho = np.where(s > 0, rho_of(np.nan_to_num(x[i]), par), 0.0)     # a rival on level l invests x(l, s)
    W = np.zeros(2)
    for u, p_u in rival_outcomes(n, rho):
        for zeta, p_zeta in ((0, 1.0 - par.delta), (1, par.delta)):
            for entrant, p_e in ((0, 1.0 - p_entry), (1, p_entry)):
                if p_e == 0.0:
                    continue
                for nu in (0, 1):
                    s_next = next_state(n, u, omega + nu, entrant, zeta, par)
                    omega_next = min(omega + nu - zeta, par.K)          # 0: the firm has left, V[:, 0] = phi
                    W[nu] += p_u * p_zeta * p_e * V[sp.index(s_next), omega_next]
    return W


def entry_value(j, V, x, sp, par):
    """V^e(s^x) at the post-exit state with index j, equation (Ve): the incumbents stay and invest x(l, s^x); the
    entrant does not invest and appears on omega^e - zeta."""
    s_post = sp.s[j].astype(np.int64)
    rho = np.where(s_post > 0, rho_of(np.nan_to_num(x[j]), par), 0.0)
    Ve = 0.0
    for u, p_u in rival_outcomes(s_post, rho):
        for zeta, p_zeta in ((0, 1.0 - par.delta), (1, par.delta)):
            s_next = next_state(s_post, u, None, True, zeta, par)
            Ve += p_u * p_zeta * V[sp.index(s_next), par.omega_e - zeta]
    return par.beta * Ve


def exit_decisions(v_stay, occupied, phi):
    """Exit, equation (chi), in the package's order: a firm exits if staying is worth at most phi on its level or on
    any higher level of its state."""
    exits_here = occupied & (v_stay <= phi)
    exit_at_or_above = np.cumsum(exits_here[:, ::-1], axis=1)[:, ::-1] > 0
    return occupied & exit_at_or_above


def sweep(V, x, chi, profit, sp, par):
    """One sweep of the conventional method: (V, x, chi) of the previous sweep -> (V, x, chi, lambda) of this one."""
    # 1. entry at every post-exit state with room for an entrant, equations (Ve) and (lambda)
    lam = np.array([sp.n[j] < sp.Nbar and entry_value(j, V, x, sp, par) >= par.phi_e for j in range(sp.S)])
    # 2. investment and the value of staying at every state vector, equations (W), (x) and (bellman)
    v_stay, x_new = sp.empty_table(), sp.empty_table()
    for i, omega in zip(sp.row_state, sp.row_level):
        W0, W1 = continuation_values(omega, i, V, x, chi, lam, sp, par)
        x_new[i, omega] = invest(W1 - W0, par)
        rho = rho_of(x_new[i, omega], par)
        v_stay[i, omega] = profit[i, omega] - x_new[i, omega] + par.beta * (W0 + rho * (W1 - W0))
    # 3. exit, equation (chi), and V = max{phi, value of staying}
    chi_new = exit_decisions(v_stay, sp.occupied, par.phi)
    V_new = np.where(chi_new, par.phi, v_stay)
    V_new[:, 0] = par.phi
    return V_new, np.where(chi_new, 0.0, x_new), chi_new, lam

# %% [markdown]
# We check our price game and sweep against the package's profits and `C.sweep_numpy` on a table far from the fixed
# point, where the sweep changes exit and entry decisions: the shipped exact MPE at $\bar N = 4$ with random factors on
# every investment and every $V - \phi$.

# %%
exact4 = data.load_solution(4)
tab4 = C.make_table(Nbar, par)                           # the package: profits and the successor index at Nbar = 4
rng = np.random.default_rng(0)
V0 = par.phi + (exact4.V - par.phi) * rng.uniform(-1.0, 1.5, exact4.V.shape)    # some values fall below phi
V0[:, 0] = par.phi
x0 = exact4.x * rng.uniform(0.5, 1.5, exact4.x.shape)
chi0 = exit_decisions(V0, sp.occupied, par.phi)
V1, x1, chi1, lam1 = sweep(V0, x0, chi0, profit_ours, sp, par)          # our price game and sweep
pkg = C.sweep_numpy(V0, x0, chi0, tab4)                                 # the package's
gap = max(np.nanmax(np.abs(V1 - pkg[0])), np.nanmax(np.abs(x1 - pkg[1]))) / np.nanmax(np.abs(pkg[0]))
checks.report("our price game and sweep vs the package, sup of |dV| and |dx| / max |V|", gap, checks.TOL_SAME_SWEEP)
assert np.array_equal(chi1, pkg[2]) and np.array_equal(lam1, pkg[3]), "exit or entry decisions differ"
print(f"the sweep changes {int(((chi1 != chi0) & sp.occupied).sum()):,} exit decisions and sets "
      f"{int(lam1.sum()):,} entries; both sweeps agree on every decision")

# %% [markdown]
# ## The cap loop
#
# Pakes and McGuire solve $\bar N = 1, 2, \dots$ in turn, each cap from the solution with one firm fewer
# (`C.initial_values`). At each cap we sweep until no value changes by more than $10^{-5}$. Our loop uses the
# package's vectorized sweep, which computes the same sweep as ours (the check above) about 60 times faster.

# %%
def cap_loop(Nbar_max, par, tol=P.TOL):
    """The conventional method: solve Nbar = 1, ..., Nbar_max in turn, each cap from the solution with one firm
    fewer, and stop at each cap when no value changes by more than tol (sup norm)."""
    solutions, prev = [], None
    for N in range(1, Nbar_max + 1):
        t0 = time.perf_counter()
        tab = C.make_table(N, par)                       # profits and the successor index of this cap
        V, x, chi = C.initial_values(N, par, prev)       # start from the solution with one firm fewer
        for count in range(1, P.MAXIT + 1):
            V_new, x, chi, lam = C.sweep_numpy(V, x, chi, tab)[:4]
            change = np.nanmax(np.abs(V_new - V))        # sup-norm change of the values
            V = V_new
            if change < tol:
                break
        prev = C.Solution(N, par, V, x, chi, lam, info=dict(sweeps=count))
        solutions.append(prev)
        print(f"Nbar = {N}: {tab.space.S:6,} states, {count:3d} sweeps, {time.perf_counter() - t0:4.1f} s")
    return solutions


sol4 = cap_loop(Nbar, par)[-1]

# %% [markdown]
# ## The cap of Pakes and McGuire (1994), $\bar N = 6$
#
# At $\bar N = 4$ the cap binds: about a third of the simulated periods below start at the cap, with 4 firms.
# Pakes and McGuire (1994) use $\bar N = 6$, where fewer than 1 percent do. With 20 times as many states, solving
# $\bar N = 5$ and 6 with the NumPy sweep would take about a quarter of an hour on an M1 Max, so we load the exact MPE
# shipped in `data/`.
#
# In the figure a firm's value rises with its level and flattens at the top, where the utility of quality levels off.
# Investment peaks at levels 6 and 7, near the kink of $g$, where a success raises profits the most. Rivals on level 7
# lower both, and with two or three of them the firm exits on more levels.

# %%
if RUN_EXPENSIVE:
    sol6 = C.solve(6, par, start=C.solve(5, par, start=sol4, verbose=True), verbose=True)
else:
    sol6 = data.load_solution(6)
levels = np.arange(1, par.K + 1)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
for k, style in enumerate(("-", "--", "-.", ":")):
    s = np.zeros((par.K, par.K + 1), dtype=np.int64)
    s[np.arange(par.K), levels] = 1                      # the firm on each level ...
    s[:, 7] += k                                         # ... and k rivals on level 7
    i = sol6.space.index(s)
    value, out = sol6.V[i, levels], sol6.exit[i, levels]
    label = "no rivals" if k == 0 else f"{k} rival{'s' if k > 1 else ''} on level 7"
    line, = axes[0].semilogy(levels, value, style, lw=2.2, label=label)
    axes[0].semilogy(levels[out], value[out], "x", color=line.get_color(), ms=9, mew=2)
    axes[1].plot(levels, sol6.x[i, levels], style, lw=2.2, color=line.get_color(), label=label)
for ax, name in zip(axes, (r"value $V(\omega, s)$ (log scale; $\times$: exit)", r"investment $x(\omega, s)$")):
    ax.set(xlabel=r"own quality level $\omega$", ylabel=name, xticks=levels[::2], title=r"exact MPE, $\bar N = 6$")
    ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## The check
#
# **The fixed point.** Our cap loop stopped at a change of $\varepsilon = 10^{-5}$. In value function iteration with
# discount factor $\beta$, that can leave it $\beta \varepsilon / (1 - \beta) \approx 1.2 \times 10^{-4}$ from the
# fixed point. So we continue it to $10^{-8}$, the tolerance of the shipped MPE, after which the two should agree to
# within $2 \beta / (1 - \beta) \times 10^{-8}$ (`checks.TOL_SAME_FIXED_POINT`), with equal exit and entry decisions.

# %%
sol4_tight = C.solve(Nbar, par, tol=P.TOL_TIGHT, start=(sol4.V, sol4.x, sol4.exit))
gap = checks.compare(sol4_tight, exact4)
checks.report("Nbar = 4 fixed point vs the shipped MPE, sup |V - V_ref|", gap["V_abs"], checks.TOL_SAME_FIXED_POINT)
assert gap["exit_diff"] == 0 and gap["entry_diff"] == 0, "exit or entry decisions differ from the shipped MPE"
print(f"{sol4_tight.info['sweeps']} more sweeps; no exit or entry decision differs")

# %% [markdown]
# **The industry.** We simulate 10 paths of 10,000 periods, each from one firm on the entry level. At $\bar N = 6$
# the cell prints PASS if the shares of periods with $n$ firms match the shipped simulation of the same MPE up to a
# $z$-score of `checks.TOL_Z`. Pakes and McGuire (1994, Table 1) report 63.0, 35.3, 1.6 and 0.1 percent for 3 to 6
# firms. Their exact solution in Pakes and McGuire (2001) has more periods with 5 and 6 firms, close to ours, so the
# target is the simulation of the exact MPE.

# %%
T = 2000 if QUICK else P.SIM_T
paths4, paths6 = simulate.simulate(sol4, T=T, seed=0), simulate.simulate(sol6, T=T, seed=0)
sim4, sim6 = simulate.summarize(paths4), simulate.summarize(paths6)
ref = data.load_moments()["exact_M5"]["6"]
print(f"percent of periods with n firms\n{'n':>2} {'Nbar = 4':>9} {'Nbar = 6':>9} {'shipped, Nbar = 6':>18}")
for n in range(1, 7):
    print(f"{n:>2} {sim4['firms_pct'].get(n, dict(mean=0.0))['mean']:9.2f} {sim6['firms_pct'][n]['mean']:9.2f} "
          f"{ref['firms_pct'][str(n)]['mean']:18.2f}")
if not QUICK:                                            # QUICK mode: shorter paths, not checked
    checks.shares_zscore(paths6, ref)

# %% [markdown]
# ## What's next
#
# Notebook 01 runs the same sweep in JAX and checks it against this notebook at $\bar N = 4$. It then measures how the
# time to convergence grows with $\bar N$, the curse of dimensionality that the deep learning method addresses.
#
# ## Exercises
#
# 1. **The investment rule.** Check (x), including the corner $x = 0$ when $\Delta W \le 1/(\beta a)$, against a
#    numerical maximization of $-x + \beta \rho(x) \Delta W$ for random values of $\Delta W$.
# 2. **A higher entry cost.** Raise $\phi^e$ from 0.2 to 0.4 (`par.replace(phi_e=0.4)`), run the cap loop to
#    $\bar N = 4$ and simulate. How does the number of firms shift, and does the cap still bind?
#
# Worked solutions follow. Try the exercises first.

# %% [markdown]
# ---
# ## Worked solutions
#
# **Exercise 1.** We maximize with a bounded scalar search (Brent's method). The objective is concave in $x$, so the
# search finds the global maximum. The objective is flat at its maximum, so the search locates the maximizer only to
# about the square root of machine precision times the scale of $x$.

# %% tags=["solution"] jupyter={"source_hidden": true} cellView="form"
#@title Worked solution (double-click to show the code)
from scipy.optimize import minimize_scalar

rng = np.random.default_rng(1)
dW = np.concatenate([rng.uniform(0.0, 1.0 / (par.beta * par.a), 20), rng.uniform(0.0, 60.0, 200)])
x_formula = invest(dW, par)
x_numeric = np.empty_like(dW)
for k, d in enumerate(dW):
    objective = lambda x: -(-x + par.beta * rho_of(x, par) * d)          # minimize the negative
    res = minimize_scalar(objective, bounds=(0.0, 20.0), method="bounded", options=dict(xatol=1e-12))
    x_numeric[k] = res.x
print(f"{len(dW)} draws of DeltaW in [0, {dW.max():.0f}], {int((dW <= 1 / (par.beta * par.a)).sum())} of them below "
      f"1 / (beta a) = {1 / (par.beta * par.a):.3f}")
print(f"largest gap between equation (x) and the numerical maximizer: {np.max(np.abs(x_formula - x_numeric)):.1e}")
print(f"largest numerical maximizer where DeltaW <= 1 / (beta a): {x_numeric[dW <= 1 / (par.beta * par.a)].max():.1e}")

# %% [markdown]
# **Exercise 2.** A higher entry cost makes entry worth less, so the entrant enters at fewer post-exit states. The
# industry spends more periods with 3 firms and fewer with 4, and entry and exit become rarer. The cap still binds at
# $\bar N = 4$, because more than 1 percent of periods start with 4 firms.

# %% tags=["solution"] jupyter={"source_hidden": true} cellView="form"
#@title Worked solution (double-click to show the code)
par_hi = par.replace(phi_e=0.4)
sim_hi = simulate.summarize(simulate.simulate(cap_loop(Nbar, par_hi)[-1], T=T, seed=0))
print(f"\npercent of periods with n firms at Nbar = {Nbar}")
print(f"{'n':>2} {'phi_e = ' + str(par.phi_e):>12} {'phi_e = ' + str(par_hi.phi_e):>12}")
for n in range(1, Nbar + 1):
    print(f"{n:>2} {sim4['firms_pct'][n]['mean']:12.2f} {sim_hi['firms_pct'][n]['mean']:12.2f}")
print(f"mean number of firms: {sim4['firms_mean']['mean']:.2f} -> {sim_hi['firms_mean']['mean']:.2f}; periods with "
      f"entry or exit: {sim4['entry_or_exit']['mean']:.1f} -> {sim_hi['entry_or_exit']['mean']:.1f} percent")
