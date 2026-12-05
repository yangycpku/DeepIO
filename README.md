# DeepIO

DeepIO is the tutorial code for Daniel Yi Xu and Yucheng Yang, "Markov Perfect Industry Dynamics with Deep Learning" (working paper, 2026).
The paper computes Markov perfect equilibria (MPE) of dynamic oligopoly models with a deep learning method.
The notebooks start from the conventional method on the Pakes and McGuire (1994) quality ladder model and build up the deep learning method one step at a time, in JAX.
They are written for readers who know Ericson-Pakes models but have not trained neural networks (NNs) or used JAX.
This is the tutorial repository, not the paper's replication package.

<img src="assets/runtime_pm.png" width="700" alt="Time to convergence against the market size M for the conventional and the deep learning methods">

The time to convergence of the conventional method grows with the number of firms the market supports, and that of the deep learning method does not.
On 48 CPU threads the conventional method would take 16 to 17 days at market size $M = 20$.
The deep learning method takes 6.0 to 10.6 minutes on one GPU at every market size the paper timed, from $M = 5$ to 100.

## The notebooks

Read them in order from notebook 00. Each adds one step and checks its result.

| # | Notebook | Open in Colab | Runtime |
|---|---|:---:|:---:|
| 00 | [The conventional method in NumPy](tutorials/00_conventional_numpy.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yangycpku/DeepIO/blob/main/tutorials/00_conventional_numpy.ipynb) | ~30 s, CPU |
| 01 | [The conventional method in JAX](tutorials/01_conventional_jax.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yangycpku/DeepIO/blob/main/tutorials/01_conventional_jax.ipynb) | ~25 s, CPU |
| 02 | [Deep learning method I: NNs replace the table](tutorials/02_nn_every_state.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yangycpku/DeepIO/blob/main/tutorials/02_nn_every_state.ipynb) | ~3 min, GPU |
| 03 | [Deep learning method II: simulation for states and expectations](tutorials/03_sampled_states.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yangycpku/DeepIO/blob/main/tutorials/03_sampled_states.ipynb) | ~5 min, GPU |
| 04 | [Deep learning method III: large markets](tutorials/04_large_markets.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yangycpku/DeepIO/blob/main/tutorials/04_large_markets.ipynb) | ~19 min, GPU |

CPU times are on an Apple M1 Max, GPU times on a Colab G4 (NVIDIA RTX PRO 6000).
On Colab, choose a GPU runtime for notebooks 02 to 04 (Runtime > Change runtime type), then Runtime > Run all.
The first code cell clones the repository and installs the package.

## Run locally

DeepIO needs Python 3.11 or newer.

```bash
git clone https://github.com/yangycpku/DeepIO.git
cd DeepIO
python3 -m venv .venv
source .venv/bin/activate
pip install -e . jupyterlab
jupyter lab tutorials/00_conventional_numpy.ipynb
```

On Linux with an NVIDIA GPU, add JAX's CUDA wheels with `pip install -U "jax[cuda12]"`.
To run the tests, install with `pip install -e ".[dev]"` and run `pytest`.

## License and citation

MIT, see [LICENSE](LICENSE). If you use this code, please cite the paper:

```bibtex
@unpublished{xuyang2026,
  author = {Xu, Daniel Yi and Yang, Yucheng},
  title  = {Markov Perfect Industry Dynamics with Deep Learning},
  year   = {2026},
  note   = {Working paper}
}
```
