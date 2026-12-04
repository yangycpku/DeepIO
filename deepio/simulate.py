"""Industry paths under a solution, and the moments of Pakes and McGuire (1994) Table 1.

Timing of a period (Section 2.1 of the paper), from the industry state s at the start of the period:
  1. the incumbents count toward the number of firms of the period (PM94 Table 1 counts firms at the start);
  2. firms exit by the exit policy chi(omega, s); the rest form the post-exit state s^x;
  3. the potential entrant enters if lambda(s^x) = 1 (it then appears next period on omega^e - zeta);
  4. each staying firm on level l succeeds with probability rho(x(l, s)), independently;
  5. the common shock zeta ~ Bernoulli(delta) moves every firm down one level; firms that reach level 0 leave.
Paths start from one firm on the entry level omega^e, as in PM94's simulations. Paths run side by side (vectorized)
from one numpy Generator, so a seed fixes all of them.

Coupled random numbers (`coupled=True`). Each path has its own Generator, seeded from (seed, path), and every period
draws a fixed block of Nbar + 2 uniforms, as the research simulator pm_sim.py does (pm_sim.py:70, 78, 143-148): one
for entry (the entrant comes if u < lambda), one per firm slot, firms ordered by level from the top down (a firm on
level l succeeds if u < rho(x(l, s))), and one for the shock (zeta = 1 if u <= delta). A small change of a policy then
leaves the random numbers of every path in place, so two solutions are compared under the same draws. The default
draws binomials from one shared Generator (NumPy consumes no draw where n = 0 or p = 0), which keeps the outputs of
notebook 00 unchanged.
"""
import numpy as np

from . import params as P
from .states import rank, tuples_from_counts


def step(s, sol, rng):
    """One period for industries s (B, K + 1). Returns (s_next, info) with info: n_exit, entered, x_total, zeta."""
    par, sp = sol.par, sol.space
    K = par.K
    i = rank(s, sp.T)
    chi = sol.exit[i]
    stay = np.where(chi, 0, s)
    n_exit = (s - stay).sum(1)
    entered = sol.entry[rank(stay, sp.T)]
    x = np.where(stay > 0, sol.x[i], 0.0)
    rho = par.a * x / (1.0 + par.a * x)
    up = rng.binomial(stay, rho)                                           # successes per level
    zeta = rng.random(len(s)) < par.delta
    pre = np.zeros((len(s), K + 2), dtype=np.int64)                        # before the shock, levels 0..K+1
    pre[:, :K + 1] = stay - up
    pre[:, 1:] += up
    pre[:, par.omega_e] += entered
    nxt = np.where(zeta[:, None], pre[:, 1:], pre[:, :K + 1])
    nxt[:, K] += np.where(zeta, 0, pre[:, K + 1])                          # a firm on K that succeeds stays on K
    nxt[:, 0] = 0                                                          # level 0: the firm has left
    return nxt, dict(n_exit=n_exit, entered=entered, x_total=(stay * x).sum(1), zeta=zeta)


def step_coupled(s, sol, U):
    """One period for industries s (B, K + 1) with the block of uniforms U (B, Nbar + 2) of each path: U[:, 0] for
    entry, U[:, 1:Nbar + 1] for the firm slots (firms ordered by level from the top down), U[:, -1] for the shock.
    Returns (s_next, info) as `step`."""
    par, sp, Nbar = sol.par, sol.space, sol.Nbar
    K = par.K
    i = rank(s, sp.T)
    chi = sol.exit[i]
    stay = np.where(chi, 0, s)
    n_exit = (s - stay).sum(1)
    entered = sol.entry[rank(stay, sp.T)] & (U[:, 0] < 1.0)                # lambda in {0, 1}: u < lambda
    x = np.where(stay > 0, sol.x[i], 0.0)
    rho = par.a * x / (1.0 + par.a * x)
    lev = tuples_from_counts(stay, Nbar)                                    # (B, Nbar) levels of the slots, top down
    rho_slot = np.take_along_axis(rho, lev, axis=1)
    win = (lev > 0) & (U[:, 1:Nbar + 1] < rho_slot)
    up = np.zeros_like(stay)
    np.add.at(up, (np.repeat(np.arange(len(s)), Nbar), lev.ravel()), win.ravel().astype(up.dtype))
    up[:, 0] = 0
    zeta = U[:, -1] <= par.delta
    pre = np.zeros((len(s), K + 2), dtype=np.int64)
    pre[:, :K + 1] = stay - up
    pre[:, 1:] += up
    pre[:, par.omega_e] += entered
    nxt = np.where(zeta[:, None], pre[:, 1:], pre[:, :K + 1])
    nxt[:, K] += np.where(zeta, 0, pre[:, K + 1])
    nxt[:, 0] = 0
    return nxt, dict(n_exit=n_exit, entered=entered, x_total=(stay * x).sum(1), zeta=zeta)


def simulate(sol, T=P.SIM_T, paths=P.SIM_PATHS, seed=0, burn=0, record_states=False, coupled=False):
    """Simulate `paths` industries for burn + T periods from one firm on omega^e; statistics use the last T.
    coupled=True draws the random numbers per path in a fixed block per period (see the module docstring).

    Returns a dict with, per path: firms_pct (paths, Nbar + 1) percent of periods with n firms at the start of the
    period; entry_and_exit, entry_only, exit_only, entry_or_exit (percent of periods); invest_mean (average total
    investment per period); firms_mean (average number of firms at the start of the period). With record_states the
    dict also holds the state at the start of every recorded period, states (T, paths, K + 1) int8."""
    par, Nbar = sol.par, sol.Nbar
    rng = np.random.default_rng(seed)
    if coupled:
        rngs = [np.random.default_rng((seed, p)) for p in range(paths)]
    s = np.zeros((paths, par.K + 1), dtype=np.int64)
    s[:, par.omega_e] = 1
    counts = np.zeros((paths, Nbar + 1))
    ent = np.zeros((T, paths), bool)
    ext = np.zeros((T, paths), bool)
    inv = np.zeros((T, paths))
    nfirm = np.zeros((T, paths))
    states = np.zeros((T, paths, par.K + 1), dtype=np.int8) if record_states else None
    for t in range(burn + T):
        n = s.sum(1)
        if coupled:
            U = np.stack([g.random(Nbar + 2) for g in rngs])
            s_next, info = step_coupled(s, sol, U)
        else:
            s_next, info = step(s, sol, rng)
        if t >= burn:
            k = t - burn
            counts[np.arange(paths), n] += 1
            ent[k], ext[k], inv[k], nfirm[k] = info['entered'], info['n_exit'] > 0, info['x_total'], n
            if record_states:
                states[k] = s
        s = s_next
    pct = lambda a: 100.0 * a.mean(0)
    out = dict(T=T, paths=paths, seed=seed, burn=burn, Nbar=Nbar, coupled=coupled,
               firms_pct=100.0 * counts / T,
               entry_and_exit=pct(ent & ext), entry_only=pct(ent & ~ext), exit_only=pct(ext & ~ent),
               entry_or_exit=pct(ent | ext), invest_mean=inv.mean(0), firms_mean=nfirm.mean(0))
    if record_states:
        out['states'] = states
    return out


def summarize(sim):
    """Mean, min and max over paths of every moment of `simulate` (firm shares by number of firms)."""
    out = {}
    for k in ('entry_and_exit', 'entry_only', 'exit_only', 'entry_or_exit', 'invest_mean', 'firms_mean'):
        a = np.asarray(sim[k], dtype=float)
        out[k] = dict(mean=float(a.mean()), min=float(a.min()), max=float(a.max()))
    fp = np.asarray(sim['firms_pct'])
    out['firms_pct'] = {n: dict(mean=float(fp[:, n].mean()), min=float(fp[:, n].min()), max=float(fp[:, n].max()))
                        for n in range(fp.shape[1])}
    out.update(T=sim['T'], paths=sim['paths'], seed=sim['seed'], Nbar=sim['Nbar'])
    return out
