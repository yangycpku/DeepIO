"""Checks that the notebooks and the tests share: gaps between solutions, the package's rules at a solution, and
simulated moments against a reference. Every check prints the value and the tolerance; the first check of a session
and every failed check also print the hardware (`show_hardware` prints it up front).

Two kinds of checks. Deterministic checks (a fixed point, one iteration, two implementations of one iteration) must pass
on every machine and raise when they fail. Statistical checks (simulated moments, the accuracy of an NN solution) print
PASS or FAIL and raise only when the environment variable DEEPIO_STRICT=1 is set (as in the tests). In QUICK mode
(DEEPIO_QUICK=1, the CI size of the notebooks) a statistical check prints its value with "(QUICK: not checked)" and
never raises, whatever DEEPIO_STRICT says: a QUICK run is too short to meet the thresholds.
"""
import os
import platform
import subprocess

import numpy as np

from . import params as P

# Tolerances of the deterministic checks.
# Two solutions of one MPE, each stopped when no value changes by more than TOL_TIGHT = 1e-8 in an iteration: value
# function iteration with modulus beta puts each within beta / (1 - beta) * TOL_TIGHT of the fixed point, so the two
# differ by at most 2 beta / (1 - beta) * TOL_TIGHT = 2.5e-7 in value units (sup norm, absolute).
TOL_SAME_FIXED_POINT = 2.0 * P.BETA / (1.0 - P.BETA) * P.TOL_TIGHT
TOL_SAME_ITERATION = 1e-12    # two implementations of one iteration on one table: round-off only (relative to max |V|)
TOL_Z = 3.0                   # statistical checks: largest z-score of a simulated moment against its reference

_hardware_shown = False


def cpu_name():
    """The CPU model: sysctl on macOS, /proc/cpuinfo on Linux, platform.processor() otherwise."""
    try:
        if platform.system() == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                  check=True).stdout.strip()
        if os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except Exception:          # no sysctl or no permission: fall back to what platform knows
        pass
    return platform.processor() or platform.machine()


def device():
    """The machine in a few words: the CPU model, its cores, and the GPU (or TPU) that JAX uses, if any."""
    try:
        cores = len(os.sched_getaffinity(0))          # the cores this process may use (a Slurm job's, not the node's)
    except AttributeError:                            # macOS has no sched_getaffinity
        cores = os.cpu_count()
    s = f"{cpu_name()} ({cores} cores)"
    try:
        import jax
        d = jax.devices()[0]
        if d.platform != "cpu":
            s += f", {d.platform.upper()} {d.device_kind}"
    except Exception:          # jax missing or no device: the NumPy checks still run
        pass
    return s


def hardware():
    """`device()` and the versions of the system and the libraries, in one line."""
    s = (f"{device()}; {platform.system()} {platform.machine()}, python {platform.python_version()}, "
         f"numpy {np.__version__}")
    try:
        import jax
        s += f", jax {jax.__version__} (JAX runs on {jax.default_backend().upper()})"
    except Exception:
        pass
    return s


def show_hardware():
    """Print the hardware once, so that later checks need not repeat it."""
    global _hardware_shown
    print(f"hardware: {hardware()}")
    _hardware_shown = True


def report(name, value, tol, kind="deterministic", verbose=True, fmt=None):
    """Print `name: value (tolerance tol) PASS/FAIL` and return the outcome; raise on a failed deterministic check,
    and on a failed statistical check when DEEPIO_STRICT=1. With DEEPIO_QUICK=1 a statistical check prints its value
    with "(QUICK: not checked)", returns True and never raises. The hardware is printed with the first check of a
    session (unless `show_hardware` printed it) and with every failed check. fmt (for example ".0f" for counts)
    formats both the value and the tolerance; by default they print as .3e and .1e."""
    global _hardware_shown
    shown = f"{value:{fmt}} (tolerance {tol:{fmt}})" if fmt else f"{value:.3e} (tolerance {tol:.1e})"
    if kind == "statistical" and os.environ.get("DEEPIO_QUICK") == "1":
        if verbose:
            print(f"{name}: {shown} (QUICK: not checked)")
        return True
    ok = bool(value <= tol)
    if verbose:
        hw = "" if ok and _hardware_shown else f"  [{hardware()}]"
        print(f"{name}: {shown} {'PASS' if ok else 'FAIL'}{hw}")
        _hardware_shown = True
    if not ok and (kind == "deterministic" or os.environ.get("DEEPIO_STRICT") == "1"):
        raise AssertionError(f"{name}: {value:.3e} > {tol:.1e}")
    return ok


def compare(sol, ref):
    """Gaps between two solutions on the same table: sup |V - V_ref| (absolute and relative to max |V_ref|),
    sup |x - x_ref|, and the number of exit and entry decisions that differ."""
    occ = ref.space.occupied
    scale = float(np.max(np.abs(ref.V[occ])))
    dV = float(np.max(np.abs(sol.V - ref.V)[occ]))
    return dict(V_abs=dV, V_rel=dV / scale, x_abs=float(np.max(np.abs(sol.x - ref.x)[occ])),
                exit_diff=int(np.sum((sol.exit != ref.exit) & occ)), entry_diff=int(np.sum(sol.entry != ref.entry)),
                value_scale=scale)


def one_iteration(sol, tab=None, backend="numpy"):
    """Apply one iteration of the conventional method to a solution: the sup-norm change of the values (absolute and
    relative to max |V|), of the investments, and the number of exit and entry decisions that change. At an exact
    fixed point all of them are zero; a table solved to tolerance tol moves by less than tol."""
    from .conventional import JaxIteration, Solution, make_table, iteration_numpy
    tab = tab or make_table(sol.Nbar, sol.par)
    if backend == "numpy":
        V, x, chi, lam, _ = iteration_numpy(sol.V, sol.x, sol.exit, tab)
    else:
        import jax.numpy as jnp
        out = JaxIteration(tab, method=backend)(jnp.asarray(sol.V), jnp.asarray(sol.x), jnp.asarray(sol.exit))
        V, x, chi, lam = (np.asarray(a) for a in out)
    return compare(Solution(sol.Nbar, sol.par, V, x, chi, lam), sol)


def package_rules(sol, tab=None, exit_order=True):
    """Do the package's rules (Appendix B.2 of the paper) change the MPE of equations (bellman) to (lambda)?

    Exit order. The package makes a firm exit if staying is worth at most phi on its level or on a higher level of its
    state. `forced_exits` counts the firms that exit although staying is worth more than phi, and `exit_margin` is
    the smallest |value of staying - phi| over all state vectors (one NumPy iteration from the solution gives the values
    of staying; skipped if exit_order=False).
    Entry state. At a state vector (omega, s) whose own policy is to exit, the package reads the entry decision at the
    post-exit state s^x of the policies, which leaves the firm out, while equation (W) reads it at
    s~^x = s^x + e_omega, which keeps the firm. `entry_differ` counts the state vectors where lambda(s^x) and
    lambda(s~^x) differ, and `entry_differ_with_room` those among them where an entrant fits next to the firm,
    n(s~^x) < Nbar, the only case in which the two rules give different continuation values.
    Investment at the post-exit state. `exits_at_post` counts the post-exit states s^x at which an incumbent exits,
    and `x_post_gap` is max |x(l, s^x) - x(l, s)|: the investment that the entrant expects in equation (Ve) against
    the investment at s."""
    sp, par, Nbar = sol.space, sol.par, sol.Nbar
    out = dict(exits=int(sol.exit.sum()))
    rows = np.nonzero(sol.exit[sp.row_state, sp.row_level])[0]
    i, own = sp.row_state[rows], sp.row_level[rows]
    post = np.where(sol.exit[i], 0, sp.s[i].astype(np.int64))
    tilde = post.copy()
    tilde[np.arange(len(rows)), own] += 1
    j_post, j_tilde = sp.index(post), sp.index(tilde)
    differ = sol.entry[j_post] != sol.entry[j_tilde]
    out.update(entry_differ=int(differ.sum()), entry_differ_with_room=int((differ & (sp.n[j_tilde] < Nbar)).sum()))
    post_all = np.where(sol.exit, 0, sp.s.astype(np.int64))
    j = sp.index(post_all)
    stay = post_all > 0
    out.update(exits_at_post=int((sol.exit[j] & stay).any(1).sum()),
               x_post_gap=float(np.max(np.where(stay, np.abs(np.nan_to_num(sol.x[j]) - np.nan_to_num(sol.x)), 0.0))))
    if exit_order:
        from .conventional import make_table, stay_value, iteration_numpy
        tab = tab or make_table(Nbar, par)
        _, _, chi, _, info = iteration_numpy(sol.V, sol.x, sol.exit, tab)
        v, _ = stay_value(tab.profit[sp.row_state, sp.row_level], info["W"][:, 1], info["W"][:, 0], par)
        v_stay = sp.empty_table()
        v_stay[sp.row_state, sp.row_level] = v
        out.update(forced_exits=int((chi & (v_stay > par.phi)).sum()),
                   exit_margin=float(np.nanmin(np.abs(v_stay - par.phi)[sp.occupied])))
    return out


def shares_in_range(sim_summary, ref_summary, slack=0.0, verbose=True):
    """Do the mean shares of periods with n firms of a simulation lie within the range over paths of a reference
    (both from `simulate.summarize`), widened by `slack` percentage points? Prints one line per n and returns
    (number of n outside the range, rows) with one row (n, mean, ref min, ref max) per n."""
    rows, outside = [], 0
    for n, r in ref_summary['firms_pct'].items():
        m = sim_summary['firms_pct'][int(n)]['mean'] if int(n) in sim_summary['firms_pct'] else 0.0
        inside = r['min'] - slack - 1e-9 <= m <= r['max'] + slack + 1e-9          # 1e-9: round-off of the means
        outside += not inside
        rows.append((int(n), m, r['min'], r['max']))
        if verbose and (r['max'] > 0 or m > 0):
            print(f"  {n} firms: {m:6.2f} percent; reference range {r['min']:.2f}-{r['max']:.2f} "
                  f"{'inside' if inside else 'OUTSIDE'}")
    return outside, rows


def shares_zscore(sim, ref_summary, tol=TOL_Z, verbose=True):
    """Statistical check of the shares of periods with n firms: for each n, the z-score of the difference between
    the mean over the paths of a simulation `sim` (from `simulate.simulate`, one row per path) and the reference mean
    (from `simulate.summarize`), |m - m_ref| / (sd sqrt(1 / P + 1 / P_ref)). The reference keeps the mean and the range
    over its P_ref paths but not their standard deviation; both simulate the same MPE with the same protocol, so the
    standard deviation sd over the P paths of `sim` stands in for both, floored at one period in T (100 / T percentage
    points), the resolution of a share. Reports the largest z-score against `tol` and returns (largest z, {n: z})."""
    fp = np.asarray(sim['firms_pct'])
    P_sim, P_ref = fp.shape[0], ref_summary['paths']
    z = {}
    for n, r in ref_summary['firms_pct'].items():
        n = int(n)
        col = fp[:, n] if n < fp.shape[1] else np.zeros(P_sim)
        sd = max(col.std(ddof=1), 100.0 / sim['T'])         # at least one period: the resolution of a share
        z[n] = float(abs(col.mean() - r['mean']) / (sd * np.sqrt(1.0 / P_sim + 1.0 / P_ref)))
    zmax = max(z.values())
    report("largest z-score of the shares of periods with n firms against the reference", zmax, tol,
           kind="statistical", verbose=verbose)
    return zmax, z
