# Data shipped with DeepIO

The exact solutions, profits and moments were written by `dev/make_data.py` on 2026-12-05 from outputs of the research code of the paper (not public), which readers do not need. The other rows name the script that wrote the file. `deepio.data` loads the files, and the tests check every hash below.

| File | Content | Source | Tolerance | Size | sha256 |
|---|---|---|---|---|---|
| `data/pm_M5_N4.npz` | exact MPE at M = 5, Nbar = 4: 8,855 industry states, 29,260 state vectors | `A_M5_N4_tol1e-8.npz` of the research code of the paper (not public), polished 2026-10-30 22:15:36 | sup-norm change 9.0e-09 < 1e-8 | 0.36 MB | 34e619fd726b705f4b91c2b65dbd2cc55986654212e4d690734b102e910f0ec7 |
| `data/pm_M5_N5.npz` | exact MPE at M = 5, Nbar = 5: 42,504 industry states, 168,245 state vectors | `A_M5_N5_tol1e-8.npz` of the research code of the paper (not public), polished 2026-10-30 22:15:29 | sup-norm change 9.2e-09 < 1e-8 | 1.79 MB | d6eeaf5946b19813020b5ca6771f262f2eea410c2e735d5fc9e14e14aff96401 |
| `data/pm_M5_N6.npz` | exact MPE at M = 5, Nbar = 6: 177,100 industry states, 807,576 state vectors | `A_M5_N6_tol1e-8.npz` of the research code of the paper (not public), polished 2026-10-30 22:15:13 | sup-norm change 9.4e-09 < 1e-8 | 7.71 MB | 2730b287099a40cfdf4476751cbc67cfd2729eaba14d6b0d17e4236fe1bb0353 |
| `data/profits_reference.npz` | research profits pi(omega, s) at every state vector with Nbar = 3 and at 2,000 random state vectors with Nbar = 6 (tests of the price game) | `A_M5_N{3,6}_tol1e-8.npz` of the research code of the paper (not public) | prices to machine precision | 49 KB | 7f76911db61f9e73d4dfe04ebabad4c22e1c05badf1a29c1f5fbd95c06eb107a |
| `data/moments.json` | exact moments at M = 5 (caps 4-7) and M = 5-15; Pakes and McGuire (1994) Table 1; Pakes and McGuire (2001) Table III | `A_M<M>_N<cap>_moments.json` of the research code of the paper (not public); the published tables from `deepio/params.py` | solutions to 1e-5 | 72 KB | 2b44581ce394db3540843abbbfb36a67b67d8b202f6080604b730956b6032155 |
| `data/timing_reference.json` | seconds per iteration of the conventional method at M = 5 against Nbar (NumPy, JAX with the successor index, JAX generic), the cap loop of the JAX path, on the machine named in the file | `dev/make_timing_reference.py` | measured times | 5 KB | 8714639cf8fdd891a64d2eccb12ee26321aebd4e7d667405bda15b1f4c4806fa |
| `data/paper_runtimes.json` | times to convergence behind the paper's runtime figure and its table of the conventional method: the conventional method on 48 threads (M = 5-15) and one thread (M = 5-10), its extrapolation to M = 16 and 20, the deep learning method with a table of profits (M = 5-13, two seeds) and without one (M = 15, 20, 50 and 100), the mean number of firms; seconds, one G4 host | `dev/make_paper_runtimes.py`, from `make_note_figures.py`, `_cost_data()`, of the research code of the paper (not public) | measured times; M = 20 conventional 16.2-17.1 days, deep learning 8.1 min | 4 KB | 62c1277db04fe45d55d9b44ec5d6ab373918c7342c4f796a256a9eb26f905b4b |

## Solution files

Each `pm_M5_N<Nbar>.npz` holds one exact MPE in counts form (see `deepio/states.py`): row i is the industry
state `states[i]`, the vector of counts of firms per quality level (column omega for level omega; column 0
is always 0), in the order of the Pakes-Gowrisankaran-McGuire package. `value[i, omega]`, `x[i, omega]`
and `exit[i, omega]` belong to a firm on level omega (NaN or False where no firm is on omega);
`value[:, 0]` is the scrap value. `entry[i]` is the entry decision at state i read as a post-exit state.
`meta` is a JSON string with the primitives and the source.

The research code stores one entry per slot. The counts form keeps the entry of the first slot on each
level. Tied slots differ by at most the gaps recorded in `meta` (about 3e-10 in values); no state splits
the exit decision of one level at M = 5.
