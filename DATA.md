# Data shipped with DeepIO

Written by `dev/make_data.py` on 2026-12-04 from the research outputs of Xu and Yang (`Finite_player/output/pmnn/exact/`), which readers do not need. `deepio.data` loads the files, and the tests check every hash below.

| File | Content | Source | Tolerance | Size | sha256 |
|---|---|---|---|---|---|
| `data/pm_M5_N4.npz` | exact MPE at M = 5, Nbar = 4: 8,855 industry states, 29,260 state vectors | `Finite_player/output/pmnn/exact/polish/A_M5_N4_tol1e-8.npz` (polished 2026-10-30 22:15:36) | sup-norm change 9.0e-09 < 1e-8 | 0.36 MB | 615a59d5ac76b2df2d7bed7b0c771620a37e60921a7e0810af8a99cd7632358e |
| `data/pm_M5_N5.npz` | exact MPE at M = 5, Nbar = 5: 42,504 industry states, 168,245 state vectors | `Finite_player/output/pmnn/exact/polish/A_M5_N5_tol1e-8.npz` (polished 2026-10-30 22:15:29) | sup-norm change 9.2e-09 < 1e-8 | 1.79 MB | 99ab4b760687745343afc7f0f5343ee1c9ba30ec43137b7119d89d374715c9de |
| `data/pm_M5_N6.npz` | exact MPE at M = 5, Nbar = 6: 177,100 industry states, 807,576 state vectors | `Finite_player/output/pmnn/exact/polish/A_M5_N6_tol1e-8.npz` (polished 2026-10-30 22:15:13) | sup-norm change 9.4e-09 < 1e-8 | 7.71 MB | b7c2d81eaa8e46b8ce76307b349c0763d730a0291a1d7f46b854402110a7afb1 |
| `data/profits_reference.npz` | research profits pi(omega, s) at every state vector with Nbar = 3 and at 2000 random state vectors with Nbar = 6 (tests of the price game) | `Finite_player/output/pmnn/exact/polish/A_M5_N{3,6}_tol1e-8.npz` | prices to machine precision | 49 KB | 444db22f6a41240bde06ebb5ff11e597cee1a5b553f5827e4e13a82f6633c99f |
| `data/moments.json` | exact moments at M = 5 (caps 4-7) and M = 5-15; PM94 Table 1; PM01 Table III | `Finite_player/output/pmnn/exact/A_M<M>_N<cap>_moments.json`; `Finite_player/code/pmnn/pm_params.py` | solutions to 1e-5 | 72 KB | ad44adbdda45d370e8e2fa25613f8be1cc90f8c9cbf219444e25fab2cff31501 |
| `data/timing_reference.json` | seconds per sweep of the conventional method at M = 5 against Nbar (NumPy, JAX with the successor index, JAX generic), the cap loop of the JAX path, on the machine named in the file | `dev/make_timing_reference.py` | measured times | 5 KB | 1319beeaa936c697fcf96b47a90ac2e427ec0b1bf8664a6020b7548273934761 |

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
