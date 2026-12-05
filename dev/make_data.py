"""Write the shipped data of DeepIO from the research outputs (run once by the authors; readers never need it).

Inputs (read-only, in output/pmnn/exact/ of the research code of the paper, which is not public):
  polish/A_M5_N{4,5,6}_tol1e-8.npz   exact MPE at M = 5 in the labelled form of the Pakes-Gowrisankaran-McGuire
                                     package (one entry per slot), solved to a sup-norm change of 1e-8
  A_M<M>_N<cap>_moments.json          simulated moments of the exact MPE, 10 paths x 10,000 periods
Outputs:
  data/pm_M5_N{4,5,6}.npz             the same MPE in counts form (deepio.data.save_solution)
  data/moments.json                   exact moments at M = 5 (caps 4-7) and M = 5-15, PM94 Table 1, PM01 Table III
  DATA.md                             source, date, tolerance and sha256 of every file

python dev/make_data.py [--research DIR]
  DIR is the root folder of the research code of the paper (not public). The environment variable DEEPIO_RESEARCH
  gives the default.
"""
import argparse
import datetime as dt
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from deepio import params as P                       # noqa: E402
from deepio.conventional import Solution             # noqa: E402
from deepio.data import DATA_DIR, save_solution, sha256   # noqa: E402
from deepio.states import from_labelled, state_space   # noqa: E402

CAPS_SHIPPED = (4, 5, 6)
PROFIT_SAMPLE = 2000
CAPS_M5_MOMENTS = (4, 5, 6, 7)
RESEARCH = 'research code of the paper (not public)'


def convert(path, par):
    """A research labelled solution -> (Solution in counts form, meta)."""
    z = np.load(path)
    meta = json.loads(str(z['meta']))
    rp = meta['par']
    assert (rp['M'], rp['K'], rp['entry_k'], rp['det_entry'], rp['phi'], rp['beta'], rp['delta'], rp['a']) == \
        (par.M, par.K, par.omega_e, par.phi_e, par.phi, par.beta, par.delta, par.a), "primitives differ"
    assert rp['phantom'] and not rp['postexit']
    D = z['dtable']
    V, gap_v = from_labelled(D, z['value'], par.K)
    x, gap_x = from_labelled(D, z['x'], par.K)
    chi, gap_e = from_labelled(D, z['exit'], par.K)
    V[:, 0] = par.phi
    sol = Solution(Nbar=D.shape[1], par=par, V=V, x=x, exit=chi, entry=z['isentry'] > 0.5)
    assert set(np.unique(z['isentry'])) <= {0.0, 1.0}, "entry decisions are not 0 or 1"
    info = dict(research_file=os.path.basename(path), research_source=RESEARCH, research_tol=meta['tol'],
        research_final_sup=meta['final_sup'],
        research_sweeps=meta['iterations'], research_polish_date=meta.get('polish', {}).get('date'),
        tied_slot_gap_value=gap_v, tied_slot_gap_x=gap_x, tied_slot_exit_split=int(gap_e))
    return sol, info


def strip_moments(d):
    """Keep the firm-count shares (at the start of the period), entry and exit rates, investment and the cap."""
    s = d['summary']
    keep = dict(entry_and_exit='pct_entry_and_exit', entry_only='pct_entry_only', exit_only='pct_exit_only',
                entry_or_exit='pct_entry_or_exit', invest_mean='invest_mean', firms_mean='active_mean_start',
                pct_at_cap='pct_at_cap_start')
    out = dict(cap=int(d['solution']['N']), T=d['T'], paths=d['seeds'], tol=d['solution']['tol'],
               converged=bool(d['solution']['converged']))
    out.update({k: s[v] for k, v in keep.items()})
    out['firms_pct'] = {k: v for k, v in s['pct_firms_active_start_of_period'].items()
                        if v['max'] > 0 or int(k) >= 2}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--research', default=os.environ.get('DEEPIO_RESEARCH'),
                    help='root folder of the research code of the paper (not public); default: $DEEPIO_RESEARCH')
    a = ap.parse_args()
    if not a.research:
        ap.error('--research DIR (or the environment variable DEEPIO_RESEARCH) is required')
    exact = os.path.join(a.research, 'output', 'pmnn', 'exact')
    par = P.params()
    os.makedirs(DATA_DIR, exist_ok=True)
    today = dt.date.today().isoformat()
    rows = []
    for N in CAPS_SHIPPED:
        src = os.path.join(exact, 'polish', f'A_M5_N{N}_tol1e-8.npz')
        sol, info = convert(src, par)
        assert info['tied_slot_exit_split'] == 0, "a state splits the exit decision of one level"
        out = DATA_DIR / f'pm_M5_N{N}.npz'
        save_solution(out, sol, created=today, tol=P.TOL_TIGHT, **info)
        rows.append((out.name, info, sol))
        print(f'{out.name}: {os.path.getsize(out) / 1e6:.2f} MB; tied-slot gaps V {info["tied_slot_gap_value"]:.1e}, '
              f'x {info["tied_slot_gap_x"]:.1e}')

    # research profits for the tests of the static game: every state vector at Nbar = 3, a sample at Nbar = 6
    prof = {}
    for N in (3, 6):
        z = np.load(os.path.join(exact, 'polish', f'A_M5_N{N}_tol1e-8.npz'))
        pi, _ = from_labelled(z['dtable'], z['profit'], par.K)
        prof[N] = pi
    sp6 = state_space(6, par.K)
    pick = np.random.default_rng(20261204).choice(sp6.R, size=PROFIT_SAMPLE, replace=False)
    i6, l6 = sp6.row_state[pick], sp6.row_level[pick]
    ppath = DATA_DIR / 'profits_reference.npz'
    np.savez_compressed(ppath, N3_profit=prof[3], N6_state=i6, N6_level=l6, N6_profit=prof[6][i6, l6],
                        meta=json.dumps(dict(source=f'A_M5_N{{3,6}}_tol1e-8.npz of the {RESEARCH}',
                                             created=today, M=par.M)))
    print(f'profits_reference.npz: {os.path.getsize(ppath) / 1e3:.1f} KB')

    # moments
    files = glob.glob(os.path.join(exact, 'A_M*_N*_moments.json'))
    by_m = {}
    for f in files:
        m = re.fullmatch(r'A_M(\d+)_N(\d+)_moments\.json', os.path.basename(f))
        if not m:                                     # variants (other entry level, more levels): not shipped
            continue
        M, N = int(m.group(1)), int(m.group(2))
        with open(f) as fh:
            by_m.setdefault(M, {})[N] = strip_moments(json.load(fh))
    exact_by_m = {}
    for M in sorted(by_m):
        caps = dict(sorted(by_m[M].items()))
        ok = [N for N, d in caps.items() if d['pct_at_cap']['mean'] < P.CAP_BIND_PCT and d['converged']]
        exact_by_m[str(M)] = dict(selected_cap=min(ok) if ok else None, caps={str(N): d for N, d in caps.items()})
    moments = dict(
        description=('Simulated moments of the exact MPE (conventional method, sup-norm tolerance 1e-5), 10 paths of '
                     '10,000 periods from one firm on the entry level, firms counted at the start of the period; '
                     'mean, min and max over paths. Rates in percent of periods; invest_mean is total investment '
                     'per period. selected_cap: the smallest cap at which fewer than 1 percent of periods start '
                     'at the cap.'),
        source=f'A_M<M>_N<cap>_moments.json of the {RESEARCH}; the published tables from deepio/params.py',
        created=today,
        exact_M5={str(N): by_m[5][N] for N in CAPS_M5_MOMENTS},
        exact_by_M=exact_by_m,
        PM94_table1=P.PM94_TABLE1, PM94_invest=P.PM94_INVEST, PM01_exact_M5_pct=P.PM01_EXACT_M5_PCT,
        PM01_table3_pct=P.PM01_TABLE3_PCT, PM01_table3_mean_n=P.PM01_TABLE3_MEAN_N)
    mpath = DATA_DIR / 'moments.json'
    with open(mpath, 'w') as fh:
        json.dump(moments, fh, indent=1)
    print(f'moments.json: {os.path.getsize(mpath) / 1e3:.1f} KB; selected caps',
          {M: d['selected_cap'] for M, d in exact_by_m.items()})

    # DATA.md
    lines = [
        '# Data shipped with DeepIO',
        '',
        f'The exact solutions, profits and moments were written by `dev/make_data.py` on {today} from outputs of the '
        f'{RESEARCH}, which readers do not need. The other rows name the script that wrote the file. `deepio.data` '
        'loads the files, and the tests check every hash below.',
        '',
        '| File | Content | Source | Tolerance | Size | sha256 |',
        '|---|---|---|---|---|---|',
    ]
    for name, info, sol in rows:
        lines.append(f'| `data/{name}` | exact MPE at M = 5, Nbar = {sol.Nbar}: {sol.space.S:,} industry states, '
                     f'{sol.space.R:,} state vectors | `{info["research_file"]}` of the {RESEARCH}, polished '
                     f'{info["research_polish_date"]} '
                     f'| sup-norm change {info["research_final_sup"]:.1e} < 1e-8 | '
                     f'{os.path.getsize(DATA_DIR / name) / 1e6:.2f} MB | {sha256(DATA_DIR / name)} |')
    lines.append(f'| `data/profits_reference.npz` | research profits pi(omega, s) at every state vector with Nbar = 3 '
                 f'and at {PROFIT_SAMPLE} random state vectors with Nbar = 6 (tests of the price game) | '
                 f'`A_M5_N{{3,6}}_tol1e-8.npz` of the {RESEARCH} | prices to machine precision | '
                 f'{os.path.getsize(ppath) / 1e3:.0f} KB | {sha256(ppath)} |')
    lines.append(f'| `data/moments.json` | exact moments at M = 5 (caps 4-7) and M = 5-15; PM94 Table 1; PM01 '
                 f'Table III | `A_M<M>_N<cap>_moments.json` of the {RESEARCH}; the published tables from '
                 f'`deepio/params.py` | '
                 f'solutions to 1e-5 | {os.path.getsize(mpath) / 1e3:.0f} KB | {sha256(mpath)} |')
    # keep the rows that other scripts write (dev/make_timing_reference.py)
    own = {name for name, _, _ in rows} | {'profits_reference.npz', 'moments.json'}
    md_path = os.path.join(ROOT, 'DATA.md')
    old = open(md_path).read().splitlines() if os.path.exists(md_path) else []
    for line in old:
        m = re.match(r'^\| `data/([^`]+)`', line)
        if m and m.group(1) not in own:
            lines.append(line)
    lines += [
        '',
        '## Solution files',
        '',
        'Each `pm_M5_N<Nbar>.npz` holds one exact MPE in counts form (see `deepio/states.py`): row i is the industry',
        'state `states[i]`, the vector of counts of firms per quality level (column omega for level omega; column 0',
        'is always 0), in the order of the Pakes-Gowrisankaran-McGuire package. `value[i, omega]`, `x[i, omega]`',
        'and `exit[i, omega]` belong to a firm on level omega (NaN or False where no firm is on omega);',
        '`value[:, 0]` is the scrap value. `entry[i]` is the entry decision at state i read as a post-exit state.',
        '`meta` is a JSON string with the primitives and the source.',
        '',
        'The research code stores one entry per slot. The counts form keeps the entry of the first slot on each',
        'level. Tied slots differ by at most the gaps recorded in `meta` (about 3e-10 in values); no state splits',
        'the exit decision of one level at M = 5.',
        '',
    ]
    with open(os.path.join(ROOT, 'DATA.md'), 'w') as fh:
        fh.write('\n'.join(lines))
    print('DATA.md written')


if __name__ == '__main__':
    main()
