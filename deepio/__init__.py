"""DeepIO: the Pakes-McGuire (1994) quality ladder model, its conventional method and the deep learning method of
Xu and Yang, "Markov Perfect Industry Dynamics with Deep Learning".

Modules: params (primitives with sources), states (state vectors in counts form), static_game (logit
Bertrand-Nash prices and profits), conventional (value function iteration in NumPy and JAX), simulate (industry
paths and moments), data (shipped exact solutions and moments), checks (comparisons shared by notebooks and tests).
For the deep learning method: nn (the value NNs), expectations (exact and stratified-sampled expectations),
training_states (simulated industries and random states), dl (Algorithm 2 of the paper) and accuracy (the paper's
accuracy measures).
Importing deepio.conventional turns on float64 in JAX, which the conventional method needs.
"""
__version__ = "0.1.0.dev0"
