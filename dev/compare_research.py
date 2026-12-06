"""Agreement of DeepIO's conventional method with the research code (Xu and Yang), at M = 5.

Checks, each written to dev/local/compare_research.json:
  1. static profits pi(omega, s) against the research tables, Nbar = 2-6;
  2. the cap loop in NumPy (Nbar = 1-5) and in JAX (Nbar = 1-6, the last cap from the NumPy Nbar = 5 solution), to a
     sup-norm change of 1e-8, against the research fixed points (shipped in data/): values, investment, exit, entry;
  3. one iteration applied to each research fixed point (Nbar = 4, 5, 6): it should move the values by about the
     research tolerance (1e-8) and change no decision;
  4. the JAX iteration (fast and generic paths) against the NumPy iteration, on random tables and on the research
     tables;
  5. simulated moments from the shipped tables (10 paths x 10,000 periods) against the research moments.

python dev/compare_research.py --research DIR [--skip-solve6]
  DIR is the root folder of the research code of the paper (not public). The environment variable DEEPIO_RESEARCH
  sets it too. Parts 1-4 read the research fixed points from DIR. --only-moments recomputes part 5 without it.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from deepio import checks, conventional as C, data, params as P, simulate, states, static_game   # noqa: E402


def log(*a):
    print(*a, flush=True)


def random_table(sp, par, rng):
    """Random values, investments and exit flags (with the package's exit order) on the table of sp."""
    occ = sp.occupied
    chi = C.exit_cascade(np.where(occ, rng.uniform(0, 5, occ.shape), np.nan), occ, 0.3)
    V = np.where(occ, rng.uniform(par.phi, 30.0, occ.shape), np.nan)
    V = np.where(chi, par.phi, V)
    V[:, 0] = par.phi
    x = np.where(chi, 0.0, np.where(occ, rng.uniform(0, 2, occ.shape), np.nan))
    return V, x, chi


def iteration_gap(a, b):
    """Gap between two iterations (V, x, chi, lam), relative to max |V|."""
    scale = np.nanmax(np.abs(b[0]))
    return dict(V_rel=float(np.nanmax(np.abs(np.asarray(a[0]) - b[0])) / scale),
                x_abs=float(np.nanmax(np.abs(np.asarray(a[1]) - b[1]))),
                exit_diff=int(np.sum(np.asarray(a[2]) != b[2])), entry_diff=int(np.sum(np.asarray(a[3]) != b[3])))


def moments_part(ref):
    """Simulated moments of the shipped tables (10 paths x 10,000 periods, seed 0) against the research moments."""
    res = {}
    mom = data.load_moments()['exact_M5']
    for N in (4, 5, 6):
        t = time.perf_counter()
        sm = simulate.summarize(simulate.simulate(ref[N], seed=0))
        rm = mom[str(N)]
        rows = {n: dict(deepio=sm['firms_pct'][int(n)], research=v) for n, v in rm['firms_pct'].items()
                if v['max'] > 0 or sm['firms_pct'][int(n)]['max'] > 0}
        eps = 1e-9                                    # round-off of means of equal percentages
        inside = all(v['research']['min'] - eps <= v['deepio']['mean'] <= v['research']['max'] + eps
                     for v in rows.values())
        rates = {k: dict(deepio=sm[k], research=rm[k]) for k in ('entry_and_exit', 'entry_only', 'exit_only',
                                                                   'entry_or_exit', 'invest_mean', 'firms_mean')}
        rates_inside = all(v['research']['min'] - eps <= v['deepio']['mean'] <= v['research']['max'] + eps
                           for v in rates.values())
        res[N] = dict(firms_pct=rows, rates=rates, shares_inside_research_range=inside,
                      rates_inside_research_range=rates_inside, seconds=time.perf_counter() - t,
                      paths=sm['paths'], T=sm['T'], seed=sm['seed'])
        log('moments', N, {n: round(v['deepio']['mean'], 2) for n, v in rows.items()}, 'inside', inside,
            rates_inside)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--research', default=os.environ.get('DEEPIO_RESEARCH'),
                    help='root folder of the research code of the paper (not public); default: $DEEPIO_RESEARCH')
    ap.add_argument('--skip-solve6', action='store_true')
    ap.add_argument('--only-moments', action='store_true', help='recompute part 5 into an existing JSON')
    a = ap.parse_args()
    if not a.only_moments and not a.research:
        ap.error('--research DIR (or the environment variable DEEPIO_RESEARCH) is required')
    path = os.path.join(HERE, 'local', 'compare_research.json')
    if a.only_moments:
        with open(path) as f:
            out = json.load(f)
        out['moments'] = moments_part({N: data.load_solution(N) for N in (4, 5, 6)})
        with open(path, 'w') as f:
            json.dump(out, f, indent=1, default=float)
        log('updated', path)
        return
    import jax
    import jax.numpy as jnp
    par = P.params()
    out = dict(hardware=checks.hardware(), loadavg_start=os.getloadavg(), date=time.strftime('%Y-%m-%d %H:%M'))
    polished = os.path.join(a.research, 'output', 'pmnn', 'exact', 'polish', 'A_M5_N{}_tol1e-8.npz')

    # 1. profits
    out['profits'] = {}
    for N in range(2, 7):
        z = np.load(polished.format(N))
        ref, _ = states.from_labelled(z['dtable'], z['profit'], par.K)
        pi = static_game.profit_table(N, par)
        occ = states.state_space(N, par.K).occupied
        out['profits'][N] = dict(max_abs=float(np.max(np.abs(pi - ref)[occ])),
                                 max_rel=float(np.max(np.abs(pi - ref)[occ] / np.abs(ref[occ]))))
        log('profits', N, out['profits'][N])

    ref = {N: data.load_solution(N) for N in (4, 5, 6)}

    # 2. fixed points
    out['fixed_point'] = {}
    t = time.perf_counter()
    sols_np = C.solve_caps(5, par, tol=P.TOL_TIGHT, backend='numpy')
    log(f'numpy cap loop 1-5 to 1e-8: {time.perf_counter() - t:.1f} s')
    for s in sols_np[3:]:
        r = checks.compare(s, ref[s.Nbar])
        r.update(iterations=s.info['iterations'], s_per_iteration=s.info['s_per_iteration'], backend='numpy',
                 tol=P.TOL_TIGHT)
        out['fixed_point'][f'numpy_N{s.Nbar}'] = r
        log('fixed point', s.Nbar, r)
    t = time.perf_counter()
    sols_jx = C.solve_caps(5, par, tol=P.TOL_TIGHT, backend='jax')
    log(f'jax cap loop 1-5 to 1e-8: {time.perf_counter() - t:.1f} s')
    for s in sols_jx[3:]:
        r = checks.compare(s, ref[s.Nbar])
        r.update(iterations=s.info['iterations'], s_per_iteration=s.info['s_per_iteration'], backend='jax',
                 tol=P.TOL_TIGHT,
                 gap_to_numpy_V_rel=checks.compare(s, sols_np[s.Nbar - 1])['V_rel'])
        out['fixed_point'][f'jax_N{s.Nbar}'] = r
        log('fixed point', s.Nbar, r)
    tab6 = C.make_table(6, par)
    if not a.skip_solve6:
        t = time.perf_counter()
        s6 = C.solve(6, par, tol=P.TOL_TIGHT, start=sols_np[4], backend='jax', tab=tab6)
        r = checks.compare(s6, ref[6])
        r.update(iterations=s6.info['iterations'], s_per_iteration=s6.info['s_per_iteration'], backend='jax',
                 tol=P.TOL_TIGHT, start='numpy solution at Nbar = 5', seconds=time.perf_counter() - t)
        out['fixed_point']['jax_N6'] = r
        log('fixed point', 6, r)

    # 3. one iteration from each research fixed point
    out['one_iteration'] = {}
    tabs = {4: C.make_table(4, par), 5: C.make_table(5, par), 6: tab6}
    for N in (4, 5, 6):
        for be in ('numpy', 'fast'):
            r = checks.one_iteration(ref[N], tabs[N], backend=be)
            r['research_final_sup'] = ref[N].info['research_final_sup']
            out['one_iteration'][f'{be}_N{N}'] = r
            log('one iteration', N, be, r)

    # 4. JAX iteration against NumPy iteration
    out['jax_vs_numpy'] = {}
    rng = np.random.default_rng(0)
    for N in (4, 5, 6):
        tab = tabs[N]
        cases = [('research', (ref[N].V, ref[N].x, ref[N].exit))]
        if N < 6:
            cases.append(('random', random_table(tab.space, par, rng)))
        for name, (V, x, chi) in cases:
            t = time.perf_counter()
            V2, x2, chi2, lam, _ = C.iteration_numpy(V, x, chi, tab)
            tn = time.perf_counter() - t
            for method in ('fast', 'generic'):
                sw = C.JaxIteration(tab, method=method, chunk=2048 if method == 'generic' else 4096)
                args = [jnp.asarray(v) for v in (V, x, chi)]
                tc = sw.compile(*args)
                t = time.perf_counter()
                o = jax.block_until_ready(sw(*args))
                r = iteration_gap(o, (V2, x2, chi2, lam))
                r.update(numpy_s=tn, jax_s=time.perf_counter() - t, compile_s=tc)
                out['jax_vs_numpy'][f'N{N}_{name}_{method}'] = r
                log('jax vs numpy', N, name, method, r)

    # 5. simulated moments from the shipped tables
    out['moments'] = moments_part(ref)
    out['loadavg_end'] = os.getloadavg()
    os.makedirs(os.path.join(HERE, 'local'), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(out, f, indent=1, default=float)
    log('wrote', path)


if __name__ == '__main__':
    main()
