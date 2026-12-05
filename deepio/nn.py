"""The two value NNs of the deep learning method: inputs, layers, output transforms and the loss (Section 2.4 of the
paper, equations (Wnn) and (fit); Appendix "Settings of the Deep Learning Method" and its table of settings).

Two NNs approximate the continuation values of equation (W), W(0 | omega, s) ~ W-hat^0 and Delta W ~ Delta W-hat
(equation (Wnn)). Each is a feedforward NN of `depth` SiLU layers of `width` units and a linear output unit (equation
(mlp) of the appendix), with its own trunk, as in the research code of the paper. The NN parameters Phi are a dict
{"n0": layers of the W-hat^0 NN, "n1": layers of the Delta W-hat NN}, each a list of (A, b) pairs.

Inputs (76 at K = 19, as in the paper's table of settings): the own level as a unit vector (K); the rivals' counts h_l =
s_l - 1{l = own} (K); the rivals' counts by distance from the own level, h_{own + d} for d = -(K - 1), ..., K - 1, zero
off the ladder (2K - 1); and the number of firms n(s) (1). The counts and n(s) are divided by Nscale (`Scales.nscale`):
1 with a table of profits at every M, max(1, Nbar / 6) without one, as in the research code of the paper. That code
folds the first layer into gathers; here the input vector is built explicitly, which gives the same map.

Outputs (paragraph "Value NNs of the quality ladder model" of the appendix). With raw outputs o0, o1:
    W-hat^0 = phi exp(clip(o0, 0, log(Vmax / phi))),   Delta W-hat = clip(2 M o1, phi - W-hat^0, Vmax - W-hat^0),
so that phi <= W-hat^0 and W-hat^0 + Delta W-hat <= Vmax = max pi / (1 - beta). The log keeps the relative accuracy
of W-hat^0 near phi, where exit is decided; the linear Delta W-hat cannot grow exponentially where the NN has not
been trained. Every use of the NNs goes through `continuation`, so the clip applies in targets, decisions and
accuracy. The output layers start at zero, so W-hat^0 = phi and Delta W-hat = 0 at Phi^0, the input
of Algorithm 2.

Loss (equation (fit) of the paper): on raw outputs, with t0 = log(max(W^j(0), 1e-6 phi) / phi),
t1 = Delta W^j / (2 M) and the weights w0 = 1 + (W^j(0) / c0)^2, w1 = (1 + |Delta W^j| / c0)^-2, with c0 = 20 with a
table of profits and c0 = 4 M without one (the same paragraph).

Precision: parameters, inputs and outputs are float32 with matmul precision "highest" (the paper's NNs are
trained in single precision). Every constructor passes the dtype explicitly, so the module behaves the same with
float64 on in JAX (deepio.conventional turns it on) or off. No JAX array is created at import.
"""
import json
import math
from dataclasses import asdict, dataclass

import jax
import jax.numpy as jnp
import numpy as np

F32 = jnp.float32
PRECISION = "highest"


@dataclass(frozen=True)
class NNConfig:
    """Size of each of the two value NNs. depth counts the first layer: depth = 3 means three SiLU layers, two of
    them hidden-to-hidden. Parameters: 303,106 at width 256 (the paper's NNs), 86,018 at 128."""
    width: int = 256
    depth: int = 3


@dataclass(frozen=True)
class Scales:
    """The output, input and loss scales of a run (paragraph "Value NNs of the quality ladder model" of the paper's
    appendix): scrap value phi; Vmax, the largest profit over (1 - beta); the market size M, which gives the Delta W
    scale 2 M; the loss scale c0 (20 with a table of profits, 4 M without one); and Nscale, the divisor of the counts in
    the inputs (1 with a table, max(1, Nbar / 6) without one)."""
    phi: float
    Vmax: float
    M: float
    c0: float = 20.0
    nscale: float = 1.0

    @property
    def dscale(self):
        return 2.0 * self.M


def nscale(Nbar):
    """max(1, Nbar / 6), the divisor of the counts in the inputs without a table of profits."""
    return max(1.0, Nbar / 6.0)


def n_inputs(K):
    return 4 * K


# ===================================================================================================== inputs
def encode(own, s, K, ns=1.0):
    """Inputs of the value NNs at state vectors (own (...), s (..., K + 1) counts including the own firm): float32
    (..., 4K) = [unit vector of own over 1..K, h / ns, h_{own + d} / ns for d = -(K-1)..K-1, n(s) / ns], ns = Nscale
    (the inputs of the paper's table of settings)."""
    own = jnp.asarray(own, jnp.int32)
    s = jnp.asarray(s, jnp.int32)
    ns = float(ns)
    lv = jnp.arange(1, K + 1, dtype=jnp.int32)
    is_own = lv == own[..., None]
    h = (s[..., 1:] - is_own.astype(jnp.int32)).astype(F32)                  # rivals' counts h_l, l = 1..K
    lev = own[..., None] + jnp.arange(-(K - 1), K, dtype=jnp.int32)          # levels own + d
    hp = jnp.concatenate([jnp.zeros(h.shape[:-1] + (1,), F32), h], axis=-1)  # hp[l] = h_l, l = 0..K
    on = (lev >= 1) & (lev <= K)
    rel = jnp.where(on, jnp.take_along_axis(hp, jnp.clip(lev, 0, K), axis=-1), jnp.zeros((), F32))
    n = s[..., 1:].sum(-1, keepdims=True).astype(F32)
    return jnp.concatenate([is_own.astype(F32), h / ns, rel / ns, n / ns], axis=-1)


# ===================================================================================================== parameters
def first_layer_scale(K):
    """The scale of each row of the first layer, as the research code of the paper draws it:
    1 / sqrt(2K + 1) for the rows of the own level, the rival counts and n(s), 1 / sqrt(4K) for the rows of the
    counts by distance (its folded first layer has 2K + 1 and 2K - 1 such inputs)."""
    r = np.full(n_inputs(K), 1.0 / math.sqrt(2 * K + 1), np.float32)
    r[2 * K:4 * K - 1] = 1.0 / math.sqrt(4 * K)
    return r


def _trunk(key, n_in, cfg, K):
    keys = jax.random.split(key, cfg.depth)
    dims = [n_in] + [cfg.width] * cfg.depth
    layers = []
    for i in range(cfg.depth):                     # N(0, 1) times the row scale; biases zero
        scale = jnp.asarray(first_layer_scale(K))[:, None] if i == 0 else 1.0 / math.sqrt(dims[i])
        A = jax.random.normal(keys[i], (dims[i], dims[i + 1]), F32) * scale
        layers.append((A.astype(F32), jnp.zeros((dims[i + 1],), F32)))
    layers.append((jnp.zeros((cfg.width, 1), F32), jnp.zeros((1,), F32)))     # zero output layer
    return layers


def init(key, cfg, K):
    """Phi^0: two separate trunks, zero biases and zero output layers, so that W-hat^0 = phi and
    Delta W-hat = 0 exactly (the input of Algorithm 2). Hidden layers are LeCun normal; the first layer scales its rows
    as the research code does (`first_layer_scale`)."""
    k0, k1 = jax.random.split(key)
    return dict(n0=_trunk(k0, n_inputs(K), cfg, K), n1=_trunk(k1, n_inputs(K), cfg, K))


def n_params(params):
    return int(sum(np.prod(a.shape) for a in jax.tree_util.tree_leaves(params)))


def config_of(params):
    """(NNConfig, K) read off the shapes of the parameters."""
    layers = params["n0"]
    return NNConfig(width=int(layers[0][0].shape[1]), depth=len(layers) - 1), int(layers[0][0].shape[0]) // 4


# ===================================================================================================== the map
def _mlp(layers, z):
    for A, b in layers[:-1]:
        z = jax.nn.silu(jnp.matmul(z, A, precision=PRECISION) + b)
    A, b = layers[-1]
    return (jnp.matmul(z, A, precision=PRECISION) + b)[..., 0]


def raw(params, z):
    """Raw outputs (o0, o1) of the two NNs at inputs z (..., 4K)."""
    return _mlp(params["n0"], z), _mlp(params["n1"], z)


def to_W(o0, o1, scales):
    """W-hat^0 and Delta W-hat from the raw outputs, with the clips of the paper's appendix (`Scales`)."""
    phi, Vmax = float(scales.phi), float(scales.Vmax)
    W0 = phi * jnp.exp(jnp.clip(o0, 0.0, math.log(Vmax / phi)))
    dW = jnp.clip(float(scales.dscale) * o1, phi - W0, Vmax - W0)
    return W0, dW


def continuation(params, scales):
    """W_fn(own, s) -> (W-hat^0, Delta W-hat), float32, at state vectors with any leading shape: equation (Wnn)."""
    K = config_of(params)[1]

    def W_fn(own, s):
        return to_W(*raw(params, encode(own, s, K, scales.nscale)), scales)
    W_fn.params, W_fn.scales = params, scales      # so that `accuracy.tables` can jit on the parameters
    return W_fn


# ===================================================================================================== the loss
def to_raw(W0, dW, scales):
    """Raw targets t0 = log(max(W0, 1e-6 phi) / phi), t1 = Delta W / (2 M), float32."""
    phi = float(scales.phi)
    W0, dW = jnp.asarray(W0, F32), jnp.asarray(dW, F32)
    return jnp.log(jnp.maximum(W0, 1e-6 * phi) / phi), dW / float(scales.dscale)


def loss_weights(W0, dW, scales):
    """w0 = 1 + (W0 / c0)^2, w1 = (1 + |Delta W| / c0)^-2, from the targets (the paper's appendix)."""
    c0 = float(scales.c0)
    W0, dW = jnp.asarray(W0, F32), jnp.asarray(dW, F32)
    return 1.0 + (W0 / c0) ** 2, 1.0 / (1.0 + jnp.abs(dW) / c0) ** 2


def loss(params, mb):
    """Equation (fit) on raw outputs: mean over the minibatch of w0 (o0 - t0)^2 + w1 (o1 - t1)^2.
    mb holds z (B, 4K), t0, t1, w0, w1 (B,)."""
    o0, o1 = raw(params, mb["z"])
    return jnp.mean(mb["w0"] * (o0 - mb["t0"]) ** 2 + mb["w1"] * (o1 - mb["t1"]) ** 2)


# ===================================================================================================== files
def save(path, params, cfg=None, meta=None):
    """One .npz with the flattened float32 parameters (n0_A0, n0_b0, ..., n1_b<depth>) and a JSON `meta` (config,
    Nbar, M, seed, status, accuracy, the run that made it)."""
    cfg = cfg or config_of(params)[0]
    arrays = {}
    for name in ("n0", "n1"):
        for i, (A, b) in enumerate(params[name]):
            arrays[f"{name}_A{i}"] = np.asarray(A, np.float32)
            arrays[f"{name}_b{i}"] = np.asarray(b, np.float32)
    head = dict(config=asdict(cfg), **(meta or {}))
    np.savez_compressed(path, meta=json.dumps(head, default=float), **arrays)


def load(path):
    """(params, cfg, meta) from a file written by `save`."""
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
        cfg = NNConfig(**meta.pop("config"))
        params = {name: [(jnp.asarray(z[f"{name}_A{i}"], F32), jnp.asarray(z[f"{name}_b{i}"], F32))
                         for i in range(cfg.depth + 1)] for name in ("n0", "n1")}
    return params, cfg, meta
