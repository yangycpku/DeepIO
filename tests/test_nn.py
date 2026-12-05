"""The value NNs: the start Phi^0, the inputs, the parameter counts, files, and float32 under either JAX precision
setting."""
import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from deepio import dl, nn
from deepio.states import state_space

ROOT = Path(__file__).resolve().parent.parent


def test_init_encode_and_counts(par):
    """Phi^0 gives W-hat^0 = phi and Delta W-hat = 0 exactly; the inputs have 4K = 76 columns, depend on s only
    through the counts, and the relative block equals h at own + d; 303,106 parameters at width 256 (the default,
    the paper's appendix) and 86,018 at width 128; the first layer's rows scaled as the research code draws them."""
    K = par.K
    sp = state_space(4, K)
    rows = np.arange(0, sp.R, 13)
    own, s = sp.row_level[rows], sp.s[sp.row_state[rows]].astype(np.int32)
    p = nn.init(jax.random.PRNGKey(0), nn.NNConfig(), K)
    W0, dW = nn.continuation(p, dl.scales_from_table(4, par))(own, s)
    assert W0.dtype == jnp.float32 and np.all(np.asarray(W0) == np.float32(par.phi)) and np.all(np.asarray(dW) == 0)
    assert nn.n_params(p) == 303106
    assert nn.n_params(nn.init(jax.random.PRNGKey(0), nn.NNConfig(width=128), K)) == 86018
    A0 = np.asarray(p["n0"][0][0])
    sd = A0.std(1)
    assert np.allclose(sd[:2 * K].mean(), 1 / np.sqrt(2 * K + 1), rtol=0.05) and np.isclose(sd[-1], 1 / np.sqrt(2 * K + 1), rtol=0.2)
    assert np.allclose(sd[2 * K:4 * K - 1].mean(), 1 / np.sqrt(4 * K), rtol=0.05)
    z = np.asarray(nn.encode(own, s, K))
    assert z.shape == (len(rows), 4 * K) == (len(rows), 76) and z.dtype == np.float32
    h = s[:, 1:] - (np.arange(1, K + 1)[None, :] == own[:, None])
    assert np.array_equal(z[:, :K], (np.arange(1, K + 1)[None, :] == own[:, None]).astype(np.float32))
    assert np.array_equal(z[:, K:2 * K], h.astype(np.float32))
    for d in (-(K - 1), -3, 0, 2, K - 1):
        lev = own + d
        on = (lev >= 1) & (lev <= K)
        expect = np.where(on, h[np.arange(len(rows)), np.clip(lev, 1, K) - 1], 0)
        assert np.array_equal(z[:, 2 * K + d + K - 1], expect.astype(np.float32))
    assert np.array_equal(z[:, -1], s[:, 1:].sum(1).astype(np.float32))
    # a state given with a different column order of its counts is the same input: the inputs see counts only
    z2 = np.asarray(nn.encode(jnp.asarray(own), jnp.asarray(s).astype(jnp.int8), K))
    assert np.array_equal(z, z2)
    z3 = np.asarray(nn.encode(own, s, K, nn.nscale(12)))                                  # Nscale = 12 / 6
    assert np.array_equal(z3[:, :K], z[:, :K]) and np.all(z3[:, K:] == z[:, K:] / 2.0)    # the own level is not scaled


def test_save_load(tmp_path, par):
    p = nn.init(jax.random.PRNGKey(3), nn.NNConfig(width=32, depth=2), par.K)
    nn.save(tmp_path / "x.npz", p, meta=dict(Nbar=4, M=5.0, run="test"))
    q, cfg, meta = nn.load(tmp_path / "x.npz")
    assert cfg == nn.NNConfig(width=32, depth=2) and meta["run"] == "test"
    for a, b in zip(jax.tree_util.tree_leaves(p), jax.tree_util.tree_leaves(q)):
        assert a.dtype == b.dtype == jnp.float32 and np.array_equal(np.asarray(a), np.asarray(b))


X64_SCRIPT = r'''
import sys, json, numpy as np
import deepio                                         # import first, then choose the precision
from deepio import dl, nn, expectations as E, params as P
import jax, jax.numpy as jnp
if sys.argv[1] == "off":
    jax.config.update("jax_enable_x64", False)
par = P.params(); Nbar = 3
from deepio.states import state_space
sp = state_space(Nbar, par.K)
cfg = dl.Config(Nbar=Nbar, width=32, steps=16, inner=2, batch=64)
sc = dl.scales_from_table(Nbar, par)
prof = dl.profit_from_table(Nbar, par)
setup = dl.Setup(par, Nbar, sc, nn.continuation, E.Sampled(8))
st = dl.init_state(cfg)
states = np.asarray(sp.s[::7], np.int32)
key = jax.random.PRNGKey(5)
dec = dl.decisions_at(st.params, states, key, prof, setup)
own, state, valid = dl.rows_of(states, Nbar)
own, state = jnp.asarray(own[valid]), jnp.asarray(state[valid])
W0t, W1t = dl.targets_at(st.params, dec, jnp.asarray(states), own, state, key, prof, setup, 256)
batch = dl.make_batch(jnp.asarray(states), own, state, W0t, W1t, sc, int(own.shape[0]))
params, opt, loss = dl.fit(st.params, st.opt_state, batch, 1e-3, cfg, key)
W0, dW = nn.continuation(params, sc)(own, jnp.asarray(states)[state])
out = dict(V=dec.V, x=dec.x, W0=dec.W0, Ve=dec.Ve, W0t=W0t, W1t=W1t, z=batch.z, t0=batch.t0, w1=batch.w1,
           W0fit=W0, dWfit=dW, loss=jnp.asarray(loss, jnp.float32))
leaves = jax.tree_util.tree_leaves(params) + [a for a in jax.tree_util.tree_leaves(opt) if jnp.issubdtype(a.dtype, jnp.floating)]
dtypes = {k: str(v.dtype) for k, v in out.items()}
dtypes["params_and_adam"] = sorted({str(a.dtype) for a in leaves})
np.savez(sys.argv[2], **{k: np.asarray(v) for k, v in out.items()})
print(json.dumps(dtypes))
'''


def test_float32_with_and_without_x64(tmp_path):
    """With float64 on in JAX (as deepio.conventional sets it), the NN parameters, inputs, outputs, targets,
    losses, Decisions, Adam state and fit outputs are float32; with float64 turned off after `import deepio`, the
    same calls give the same outputs (relative 1e-6)."""
    script = tmp_path / "x64_check.py"
    script.write_text(X64_SCRIPT)
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    res = {}
    for mode in ("on", "off"):
        r = subprocess.run([sys.executable, str(script), mode, str(tmp_path / f"{mode}.npz")], capture_output=True,
                           text=True, env=env, cwd=str(ROOT), timeout=600)
        assert r.returncode == 0, r.stderr[-3000:]
        res[mode] = json.loads(r.stdout.strip().splitlines()[-1])
    for mode in ("on", "off"):
        assert res[mode]["params_and_adam"] == ["float32"], res[mode]
        assert all(v == "float32" for k, v in res[mode].items() if k != "params_and_adam"), res[mode]
    a, b = np.load(tmp_path / "on.npz"), np.load(tmp_path / "off.npz")
    for k in a.files:
        x, y = a[k], b[k]
        ok = np.isfinite(x)
        assert np.array_equal(ok, np.isfinite(y)), k
        scale = max(np.abs(x[ok]).max(), 1e-30) if ok.any() else 1.0
        assert np.max(np.abs(x[ok] - y[ok]), initial=0.0) <= 1e-6 * scale, k
