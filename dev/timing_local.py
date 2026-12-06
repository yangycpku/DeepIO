"""Local timing of the conventional method at M = 5: seconds per iteration and time to convergence.

For each backend the cap loop runs Nbar = 1, 2, ..., Nbar_max at the default tolerance (sup-norm 1e-5), each cap
from the previous solution, with every cache cleared first. The time to convergence at cap Nbar is the cumulative
time of the loop through that cap: setup (profit table and successor index), JAX compilation (reported separately)
and the iterations. The generic JAX path (`bellman` with a table lookup) is timed per iteration only.
Writes dev/local/timing_local.json. The machine may be loaded by other work; the load averages are recorded.

python dev/timing_local.py [--numpy-max 5] [--jax-max 6] [--generic-max 5]
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from deepio import checks, conventional as C, data, params as P, states   # noqa: E402


def clear_caches():
    C.successor_table.cache_clear()
    states.state_space.cache_clear()


def cap_loop(backend, Nmax, par):
    clear_caches()
    rows, prev, cum, cum_nocompile = [], None, 0.0, 0.0
    for N in range(1, Nmax + 1):
        load0 = os.getloadavg()[0]
        t = time.perf_counter()
        tab = C.make_table(N, par)
        setup = time.perf_counter() - t
        sol = C.solve(N, par, tol=P.TOL, start=prev, backend=backend, tab=tab)
        i = sol.info
        cum += setup + i['compile_s'] + i['solve_s']
        cum_nocompile += setup + i['solve_s']
        rows.append(dict(Nbar=N, states=sol.space.S, firm_states=sol.space.R, setup_s=setup,
                         compile_s=i['compile_s'], iterations=i['iterations'],
                         s_per_iteration_median=i['s_per_iteration'],
                         s_per_iteration_min=float(np.min(i['sec_hist'])), solve_s=i['solve_s'],
                         time_to_convergence_s=cum, time_to_convergence_without_compile_s=cum_nocompile,
                         loadavg_1min=[load0, os.getloadavg()[0]]))
        print(backend, rows[-1], flush=True)
        prev = sol
    return rows


def generic_iterations(N, par, n=3):
    import jax
    import jax.numpy as jnp
    sol = data.load_solution(N) if N >= 4 else C.solve_caps(N, par)[-1]
    tab = C.make_table(N, par, successors=False)
    sw = C.JaxIteration(tab, method='generic', chunk=2048)
    a = [jnp.asarray(v) for v in (sol.V, sol.x, sol.exit)]
    tc = sw.compile(*a)
    sec = []
    for _ in range(n):
        t = time.perf_counter()
        jax.block_until_ready(sw(*a))
        sec.append(time.perf_counter() - t)
    out = dict(Nbar=N, compile_s=tc, s_per_iteration=sec, loadavg_1min=os.getloadavg()[0])
    print('generic', out, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--numpy-max', type=int, default=5)
    ap.add_argument('--jax-max', type=int, default=6)
    ap.add_argument('--generic-max', type=int, default=5)
    a = ap.parse_args()
    import jax
    par = P.params()
    out = dict(note=('Measured on a local machine that may be loaded by other work (load averages recorded). '
                     'Tolerance 1e-5 (sup norm), M = 5, cap loop from Nbar = 1, caches cleared. NumPy runs with '
                     'one BLAS thread; JAX on the CPU with its default threads.'),
               hardware=checks.hardware(), cpu=platform.processor(), cores=os.cpu_count(),
               jax_devices=[str(d) for d in jax.devices()], date=time.strftime('%Y-%m-%d %H:%M'),
               loadavg_start=os.getloadavg(), tol=P.TOL)
    out['numpy'] = cap_loop('numpy', a.numpy_max, par)
    out['jax_fast'] = cap_loop('jax', a.jax_max, par)
    out['jax_generic'] = [generic_iterations(N, par) for N in range(3, a.generic_max + 1)]
    out['loadavg_end'] = os.getloadavg()
    os.makedirs(os.path.join(HERE, 'local'), exist_ok=True)
    path = os.path.join(HERE, 'local', 'timing_local.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    print('wrote', path)


if __name__ == '__main__':
    main()
