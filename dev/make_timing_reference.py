"""Write data/timing_reference.json: the cost of one iteration of the conventional method at M = 5 against the cap Nbar,
measured on the authors' machine, a reference for the timings that notebook 01 measures.

For each Nbar = 1, ..., Nbar_max the script records the number of industry states and state vectors, the seconds to build the
profit table and the successor index, and the seconds per iteration of three implementations of the same iteration:
  numpy        deepio.conventional.iteration_numpy (precomputed successor index)
  jax_fast     deepio.conventional.JaxIteration(method="fast"), the same index on the JAX device
  jax_generic  deepio.conventional.JaxIteration(method="generic"), the Bellman step with a table lookup as the value
               function, which builds the successors on the fly (the path the NNs of notebook 02 reuse)
Each iteration is applied to the shipped exact MPE at Nbar >= 4 and to the cap-loop solution below. Times per iteration
are medians over repeats, after compilation (reported separately). The script then runs the cap loop of the JAX fast
path from Nbar = 1 to Nbar_max with cleared caches and records the iterations per cap and the time to convergence.
The machine may be loaded by other work; load averages are recorded.

python dev/make_timing_reference.py [--nbar-max 6]
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from deepio import checks, conventional as C, data, params as P, states   # noqa: E402
from deepio.data import DATA_DIR, sha256                                   # noqa: E402

OUT = DATA_DIR / 'timing_reference.json'
REPEATS = dict(numpy=3, jax_fast=5, jax_generic=3)
REPEATS_LARGE = dict(numpy=2, jax_fast=5, jax_generic=2)   # Nbar >= 6


def timed(fn, n):
    sec = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        sec.append(time.perf_counter() - t)
    return sec


def measure(N, par, small_solutions):
    import jax
    import jax.numpy as jnp
    rep = REPEATS_LARGE if N >= 6 else REPEATS
    sp = states.state_space(N, par.K)
    sol = data.load_solution(N) if N >= 4 else small_solutions[N - 1]
    t = time.perf_counter()
    tab = C.make_table(N, par, successors=False)
    profit_s = time.perf_counter() - t
    C.successor_table.cache_clear()
    t = time.perf_counter()
    succ = C.successor_table(N, par.K, par.omega_e)
    successor_s = time.perf_counter() - t
    tab = C.Table(Nbar=N, par=par, profit=tab.profit, succ=succ)
    row = dict(Nbar=N, states=sp.S, firm_states=sp.R, combinations=2 ** (N - 1), profit_table_s=profit_s,
               successor_index_s=successor_s, loadavg_1min=os.getloadavg()[0])
    sec = timed(lambda: C.iteration_numpy(sol.V, sol.x, sol.exit, tab), rep['numpy'])
    row['numpy_s_per_iteration'] = float(np.median(sec))
    a = [jnp.asarray(v) for v in (sol.V, sol.x, sol.exit)]
    for method in ('fast', 'generic'):
        sw = C.JaxIteration(tab, method=method)
        row[f'jax_{method}_compile_s'] = sw.compile(*a)
        jax.block_until_ready(sw(*a))
        sec = timed(lambda: jax.block_until_ready(sw(*a)), rep[f'jax_{method}'])
        row[f'jax_{method}_s_per_iteration'] = float(np.median(sec))
        del sw
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return row


def cap_loop(Nmax, par):
    C.successor_table.cache_clear()
    states.state_space.cache_clear()
    rows, prev, cum = [], None, 0.0
    for N in range(1, Nmax + 1):
        t = time.perf_counter()
        sol = C.solve(N, par, tol=P.TOL, start=prev, backend='jax')
        cum += time.perf_counter() - t
        i = sol.info
        rows.append(dict(Nbar=N, iterations=i['iterations'], converged=i['converged'], setup_s=i['setup_s'],
                         compile_s=i['compile_s'], solve_s=i['solve_s'], time_to_convergence_s=cum))
        print('cap loop', rows[-1], flush=True)
        prev = sol
    return rows


def update_data_md(path):
    """Write or replace the row of the timing file in DATA.md (dev/make_data.py keeps rows it does not write)."""
    md = data.DATA_MD.read_text().splitlines()
    row = (f'| `data/{path.name}` | seconds per iteration of the conventional method at M = 5 against Nbar (NumPy, JAX '
           f'with the successor index, JAX generic), the cap loop of the JAX path, on the machine named in the file '
           f'| `dev/make_timing_reference.py` | measured times | {os.path.getsize(path) / 1e3:.0f} KB | '
           f'{sha256(path)} |')
    pat = re.compile(r'^\| `data/' + re.escape(path.name) + r'`')
    idx = [k for k, line in enumerate(md) if pat.match(line)]
    if idx:
        md[idx[0]] = row
    else:
        last = max(k for k, line in enumerate(md) if line.startswith('| `data/'))
        md.insert(last + 1, row)
    data.DATA_MD.write_text('\n'.join(md) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nbar-max', type=int, default=6)
    a = ap.parse_args()
    import jax
    par = P.params()
    small = C.solve_caps(3, par)
    out = dict(description=__doc__.split('\n\n')[0].replace('\n', ' '),
               hardware=checks.hardware(), cpu=checks.cpu_name(), cores=os.cpu_count(),
               jax_devices=[str(d) for d in jax.devices()], date=time.strftime('%Y-%m-%d %H:%M'),
               loadavg_start=list(os.getloadavg()), tol=P.TOL, M=par.M)
    out['iterations'] = [measure(N, par, small) for N in range(1, a.nbar_max + 1)]
    out['cap_loop_jax_fast'] = cap_loop(a.nbar_max, par)
    out['loadavg_end'] = list(os.getloadavg())
    with open(OUT, 'w') as f:
        json.dump(out, f, indent=1)
    update_data_md(OUT)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
