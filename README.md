# DeepIO

Tutorial code for Daniel Yi Xu and Yucheng Yang, "Markov Perfect Industry Dynamics with Deep Learning" (working paper, 2026).
It teaches the paper's deep learning method on the Pakes and McGuire (1994) quality ladder model, starting from the conventional method.
It is written for readers who know Ericson-Pakes models but have not trained neural networks (NNs) or used JAX.

**Status (December 2026).** Notebooks 00 to 04 are ready: the conventional method in NumPy and in JAX, and the deep learning method in three steps.
A porting guide is in preparation.

**Start here:** notebook 00, [on GitHub](tutorials/00_conventional_numpy.ipynb) or [in Colab](https://colab.research.google.com/github/yangycpku/DeepIO/blob/main/tutorials/00_conventional_numpy.ipynb).

## The model and the conventional method

Firms invest to raise the quality level of their product, compete in prices, and enter and exit.
The market has $M$ consumers, and a larger market supports more firms: 3.42 on average at $M = 5$ and, in the NN solution, 37.90 at $M = 100$.
The industry state counts the firms on each quality level, and a firm's state vector is its own level and the industry state.
The conventional method caps the number of firms at $\bar N$ and computes a Markov perfect equilibrium (MPE) on a table over every industry state, 177,100 states at $\bar N = 6$ and $2.0 \times 10^7$ at $\bar N = 10$.
It sums each expectation over all joint investment outcomes of the rivals.

## The deep learning method

The deep learning method is value function iteration with three changes to the conventional method.

1. **NNs replace the table.** One NN approximates the firm's continuation value after its investment fails. The other approximates the value of a success, the gain in that value when the investment succeeds. Their input is the firm's state vector, and investment, exit and entry follow from them as in the conventional method.
2. **Training states and expectations are sampled.** Each iteration trains on states of industries simulated a few periods under the current NN policies, plus random states, which cover states the industry rarely visits. The targets are the continuation values at the current NNs. Their expectation over the rivals' investment outcomes is an exact sum when the outcomes are few and an average over stratified draws otherwise.
3. **A regression replaces the table update.** Gradient steps of the Adam optimizer fit the NNs to the targets by least squares. The run stops when the training residual, the Bellman residual at a set of monitored states (the change one exact iteration would make to the NN values), stops falling at the smallest learning rate (step size).

## Time to convergence

<img src="assets/runtime_pm.png" width="700" alt="Time to convergence against the market size M for the conventional and the deep learning methods">

The time to convergence of the conventional method grows with the number of firms the market supports, and that of the deep learning method does not.
The figure, from the paper, times both methods on one host with 48 CPU threads and one GPU.
On 48 threads the conventional method takes 8.9 s at $M = 5$ ($\bar N = 6$) and 2.3 hours at $M = 15$ ($\bar N = 10$).
At $M = 20$, where $\bar N$ would rise to 13, it would take 16 to 17 days (open circles: extrapolated from timed iterations, labeled with the $\bar N$ they need).
With sampled training states, the deep learning method takes 6.0 to 10.6 minutes per run on one GPU at every market size timed between $M = 5$ and 100.
At each method's own stopping rule, the conventional method on 48 threads is faster up to $M = 11$, slower from $M = 12$, and two to three orders of magnitude more accurate.

## Accuracy

The paper computes the exact MPE up to $M = 15$ and averages each measure over the states the industry visits.
With sampled training states, the NN values differ from the exact values by 0.050 to 0.20 percent of the mean value at $M = 5$ to 15.
The Bellman residual, the gap between the two sides of the Bellman equation, needs no exact solution and is at most 0.065 percent of the mean value up to $M = 100$.
Up to $M = 15$, a firm's best response to the NN policies gains at most $5.2 \times 10^{-4}$ percent of the value of following them.
At states the industry rarely or never visits, the NN values are not accurate.
These numbers are from the paper, and this repository is a tutorial, not its replication package.

## The notebooks

Each notebook adds one idea and checks its result: 00 against the shipped exact MPE, 01 against 00, 02 and 03 against the exact MPE, and 04, where the conventional method cannot compute the exact MPE, by the Bellman residual and the number of firms against the paper's.
The model stays at $M = 5$, the base case of Pakes and McGuire (1994), until notebook 04.

| # | Notebook | What changes | Colab |
|---|---|---|---|
| 00 | [The quality ladder model and the conventional method, in NumPy](tutorials/00_conventional_numpy.ipynb) | The model, and value function iteration on a table over every state vector | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yangycpku/DeepIO/blob/main/tutorials/00_conventional_numpy.ipynb) |
| 01 | [The conventional method in JAX, and its cost](tutorials/01_conventional_jax.ipynb) | The same method in JAX, and its time to convergence against the cap $\bar N$ | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yangycpku/DeepIO/blob/main/tutorials/01_conventional_jax.ipynb) |
| 02 | [NNs replace the table](tutorials/02_nn_every_state.ipynb) | The loop of the deep learning method written out: two NNs for the continuation value after a failure and the value of a success, fitted by regression at every state at $\bar N = 4$ with exact expectations | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yangycpku/DeepIO/blob/main/tutorials/02_nn_every_state.ipynb) |
| 03 | [Simulated training states and sampled expectations](tutorials/03_sampled_states.ipynb) | The same loop, imported from the package, on states of simulated industries and random states, with 64 stratified draws per expectation, at $\bar N = 6$ | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yangycpku/DeepIO/blob/main/tutorials/03_sampled_states.ipynb) |
| 04 | [No table of profits: large markets](tutorials/04_large_markets.ipynb) | The price game at each state, at $M = 20$ and $M = 100$ ($\bar N = 15$ and 55), and the time to convergence against the market size | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yangycpku/DeepIO/blob/main/tutorials/04_large_markets.ipynb) |

Notebooks 00 and 01 take about 30 s and 25 s on an Apple M1 Max CPU, and notebooks 02 to 04 need a GPU.
On a Colab G4 GPU (NVIDIA RTX PRO 6000), the GPU of the paper's times, notebooks 02, 03 and 04 take about 3, 5 and 19 minutes.
Their runs converge in 2.9 minutes (02), 4.9 minutes (03), and 7.3 and 8.5 minutes at $M = 20$ and 100 (04).
The paper's code converges in 6.0 and 6.9 minutes (two seeds) at the design of 03 and in 8.1 and 10.6 minutes at $M = 20$ and 100.
The committed `.ipynb` files carry the outputs of these reference runs and of local runs of 00 and 01.
On Colab, open a notebook from its badge and choose Runtime > Run all.
Its first code cell clones the repository and installs the `deepio` package on top of Colab's preinstalled JAX.

### Colab while the repository is private

1. In Colab, open File > Open notebook > GitHub, tick "Include private repos" and authorize Colab on GitHub.
2. Create a fine-grained GitHub token for this repository only, with read-only access to its contents and an expiry date.
3. Store the token as the Colab secret `GH_TOKEN` (key icon in the left bar) and give the notebook access to it.
4. Run the notebook. The setup cell passes the token to git through environment variables, so it never appears on the command line or in `.git/config`.

## Run locally

DeepIO needs Python 3.11 or newer (the system `python3` of macOS is older).
While the repository is private, clone it with `gh repo clone yangycpku/DeepIO`.

```bash
git clone https://github.com/yangycpku/DeepIO.git
cd DeepIO
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]" jupyterlab
jupyter lab tutorials/00_conventional_numpy.ipynb
```

On Linux with an NVIDIA GPU, add JAX's CUDA wheels with `pip install -U "jax[cuda12]"`.

`pytest` tests the package against the shipped exact MPE and runs each notebook in a quick mode, in about 7 minutes on an Apple M1 Max.
The reference outputs of notebooks 00 and 01 were computed with Python 3.14, NumPy 2.5 and JAX 0.10 on an Apple M1 Max, and those of 02 to 04 with Python 3.13, NumPy 2.4 and JAX 0.11 on the G4.

## Repository layout

- `deepio/`: the package, with the primitives, state vectors, price game, conventional method, simulation, data loaders and checks, and for the deep learning method the NNs (`nn.py`), sampled expectations, training states, Algorithm 2 (`dl.py`) and the accuracy measures.
- `tutorials/`: the notebooks and their jupytext sources, which `dev/build_notebooks.py` converts and executes.
- `tests/`: the tests (pytest).
- `data/`: exact MPE tables at $M = 5$ with $\bar N = 4$, 5 and 6, simulated moments of the exact MPE at $M = 5$ to 15, reference profits and timings, and the times behind the paper's runtime figure. [DATA.md](DATA.md) gives their sources.
- `dev/`: the authors' scripts. `make_data.py`, `make_paper_runtimes.py` and `compare_research.py` read research outputs that are not in this repository.
- `assets/` and `.github/workflows/`: the runtime figure and the tests on a CPU runner.

## Citation

If you use this code, please cite the paper:

```bibtex
@unpublished{xuyang2026,
  author = {Xu, Daniel Yi and Yang, Yucheng},
  title  = {Markov Perfect Industry Dynamics with Deep Learning},
  year   = {2026},
  note   = {Working paper}
}
```

[CITATION.cff](CITATION.cff) has the same information in the Citation File Format.

## License

MIT. See [LICENSE](LICENSE).
