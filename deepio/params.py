"""Every primitive of the Pakes-McGuire (1994) quality ladder model, with its source.

This is the one place where the numbers of the model live; every other module reads them from here.

Sources (journal page numbers):
  PM94  Pakes, A. and P. McGuire (1994), "Computing Markov-perfect Nash equilibria: numerical implications of a
        dynamic differentiated product model", RAND Journal of Economics 25(4), 555-589.
  PGM93 Pakes, A., G. Gowrisankaran and P. McGuire (1993), "Implementing the Pakes-McGuire algorithm for computing
        Markov perfect equilibria in Gauss", Yale mimeo, and its Matlab package (eql_ma.m, profit.m).
  DP07  Doraszelski, U. and A. Pakes (2007), "A framework for applied dynamic analysis in IO", Handbook of IO 3.
  PM01  Pakes, A. and P. McGuire (2001), "Stochastic algorithms, symmetric Markov perfect equilibrium, and the
        'curse' of dimensionality", Econometrica 69(5), 1261-1281.
  XY    Xu, D. and Y. Yang, "Markov Perfect Industry Dynamics with Deep Learning" (Table 1 and Appendix B).

Quality levels follow PGM93 and the paper: omega = 1, ..., K, one above the numbering of PM94, so the entry level is
omega^e = 5 and the utility of quality is g(omega) = 3 omega - 7 below the kink. Level 0 means "no firm": a firm that
falls to level 0 has left with the scrap value phi, and an empty slot is priced as a product on level 0.
The unit cost of investment is 1 (PGM93 Table 1); the investment rule of equation (x) of the paper assumes it.
"""
from dataclasses import dataclass, replace

# ------------------------------------------------------------------ dynamic primitives
BETA = 0.925        # discount factor beta. PM94 p. 572; PGM93 Table 1.
DELTA = 0.7         # probability that the outside good improves (common shock zeta = 1). PM94 p. 572.
A_INV = 3.0         # efficiency of investment a in rho(x) = a x / (1 + a x). PM94 p. 572 (eq. 6, p. 561).
PHI = 0.1           # scrap value phi, fixed and known. PM94 p. 572; PGM93 Table 1.
PHI_E = 0.2         # entry cost phi^e, fixed and known (PM94 base case). PM94 p. 572.
OMEGA_E = 5         # entry level omega^e in PGM93's numbering (PM94's level 4, eq. 10 and p. 572). XY Table 1.

# ------------------------------------------------------------------ product market (logit demand, Bertrand-Nash prices)
MC = 5.0            # marginal cost mc. PM94 p. 572; PGM93 Table 2.
M_BASE = 5.0        # market size M (number of consumers). PM94 p. 572; PGM93 Table 2.
WSTAR = 12.0        # kink w* of the utility of quality: e^g = e^q for q <= w*, e^{w*} (2 - e^{w* - q}) above.
                    # PM94 p. 572 prints the form; w* = 12 from PGM93 Table 2 and DP07 fn. 9.
Q_SCALE = 3.0       # quality of level omega: q = 3 omega - 7. PGM93 Table 2 fn. 6; Gauss qdecode in PGM93's code.
Q_SHIFT = -7.0
PHANTOM = True      # an empty slot is priced as a product on level 0 (quality -7), as in PGM93's code (XY App. B.2).
K_LEVELS = 19       # number of quality levels K. PGM93 Table 1 ("w-bar 19").

# ------------------------------------------------------------------ the cap on the number of firms
NBAR_PAPER = 6      # PM94's exact solution has at most six firms (PM94 p. 586; PM01 p. 1274).
CAP_BIND_PCT = 1.0  # a cap does not bind when fewer than this percent of periods start at the cap (PM94 p. 569, fn. 16).

# ------------------------------------------------------------------ numerical settings of the conventional method
TOL = 1e-5          # stopping rule: sup-norm change of the values (PGM93's code hard-codes 0.1). XY App. B.2.
TOL_TIGHT = 1e-8    # tighter tolerance of the reference solutions used for the checks.
MAXIT = 5000        # largest number of iterations per cap.
R_FLOOR = 1e-13     # PGM93's code clamps r = 1 / (beta a DeltaW) to [R_FLOOR, 1] in its investment rule (eql_ma.m).
PRICE_TOL = 1e-14   # the price fixed point stops when no markup changes by more than this.
PRICE_MAXIT = 500

# ------------------------------------------------------------------ simulation protocol (PM94 p. 572)
SIM_T = 10000       # periods per path, from one firm on the entry level (PM94 Tables 1-5).
SIM_PATHS = 10      # paths; we report the mean and the range over paths (PM94 used one path).

# ------------------------------------------------------------------ published targets
# PM94 Table 1 (p. 573): percent of 10,000 periods with n active firms, and entry and exit percents.
PM94_TABLE1 = dict(
    firms_pct={2: 0.0, 3: 63.0, 4: 35.3, 5: 1.6, 6: 0.1},
    entry_and_exit=13.1, entry_only=4.8, exit_only=2.0, entry_or_exit=20.1)
PM94_INVEST = 2.57  # PM94 Table 7 (p. 580): average investment per period.
# PM01 Table II column (1), "exact fixed point" at M = 5 (p. 1275): percent of periods with n firms.
PM01_EXACT_M5_PCT = {3: 61.9, 4: 34.4, 5: 3.2, 6: 0.5, 7: 0.0}
# PM01 Table III (p. 1276; = DP07 Table 30.3): the model at M = 5, ..., 10 by the stochastic algorithm, storage cap 10
# firms; percent of 100,000 periods with n firms, and the mean number of firms.
PM01_TABLE3_PCT = {
    5: {3: 58.3, 4: 33.7, 5: 6.3, 6: 1.5, 7: 0.2, 8: 0.0, 9: 0.0, 10: 0.0},
    6: {3: 0.8, 4: 77.5, 5: 16.8, 6: 4.2, 7: 0.6, 8: 0.1, 9: 0.0, 10: 0.0},
    7: {3: 0.0, 4: 48.9, 5: 41.4, 6: 7.3, 7: 2.2, 8: 0.2, 9: 0.0, 10: 0.0},
    8: {3: 0.0, 4: 4.4, 5: 62.3, 6: 25.0, 7: 6.5, 8: 1.7, 9: 0.0, 10: 0.0},
    9: {3: 0.0, 4: 0.7, 5: 33.0, 6: 44.3, 7: 15.3, 8: 5.9, 9: 0.8, 10: 0.0},
    10: {3: 0.0, 4: 0.1, 5: 7.2, 6: 41.8, 7: 34.3, 8: 13.1, 9: 3.5, 10: 0.0},
}
PM01_TABLE3_MEAN_N = {5: 3.43, 6: 4.26, 7: 4.64, 8: 5.39, 9: 5.95, 10: 6.64}


@dataclass(frozen=True)
class Params:
    """The primitives of one quality ladder model (hashable, so it can be a static argument of jax.jit).

    Paper notation: beta, delta, a, phi, phi^e (phi_e), omega^e (omega_e), mc, M, K. The cap Nbar on the number of
    firms is not a primitive of the model but a choice of the computation; functions take it separately."""
    beta: float = BETA
    delta: float = DELTA
    a: float = A_INV
    phi: float = PHI
    phi_e: float = PHI_E
    omega_e: int = OMEGA_E
    mc: float = MC
    M: float = M_BASE
    wstar: float = WSTAR
    q_scale: float = Q_SCALE
    q_shift: float = Q_SHIFT
    phantom: bool = PHANTOM
    K: int = K_LEVELS

    def replace(self, **kw):
        """A copy with some primitives changed, e.g. Params().replace(M=13)."""
        return replace(self, **kw)

    def __post_init__(self):
        assert 1 <= self.omega_e <= self.K, "the entry level must be a quality level"
        assert 0.0 <= self.delta <= 1.0 and 0.0 < self.beta < 1.0


def params(**kw):
    """The base case of PM94 (M = 5), with any primitive overridden by keyword."""
    return Params(**kw)
