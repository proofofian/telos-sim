"""A toy model of capital under three admissibility regimes.

Each history tracks one economy for T steps:

  a  share of capital in machinic (automated) activity, between 0 and 1
  c  the admissibility ceiling: the largest share the rules allow
  k  running count of interruptions (moments the rules were tightened)

Capital moves toward machinic activity by replicator dynamics, because
the machinic advantage grows with the machinic share (increasing returns):

  adv_t = delta + kappa * a_t + sigma * noise
  a_{t+1} = min(c_t, a_t + eta_t * a_t * (1 - a_t) * adv_t)

The three regimes follow the admissibility partition in Staley's work on
AI capability levels and self-optimizing capital:

  external     the ceiling c and the learning rate are set from outside
  endogenous   the system sets its own target: it accelerates whenever it
               beats a benchmark computed from its own recent past, but the
               ceiling stays fixed
  self_mod     as endogenous, and the ceiling itself moves: when capital
               presses against it with a positive advantage, the ceiling
               rises; occasional interruptions push it back down, and they get rarer
               the higher the ceiling already is (capture)

Nothing in the forward dynamics ever looks at the final step. Any pattern
that makes a history look "pulled" toward its end comes from conditioning
on that end afterwards.
"""

from dataclasses import dataclass, field

import numpy as np

REGIMES = ("external", "endogenous", "self_mod")


@dataclass
class Params:
    T: int = 200
    a0: float = 0.15
    c0: float = 0.5
    delta: float = 0.01
    kappa: float = 0.05
    sigma: float = 0.06
    eta: float = 1.0
    lam: float = 1.5          # acceleration when beating its own benchmark
    ema: float = 0.9          # memory of the self-set benchmark
    rho: float = 0.2          # how fast the ceiling rises under pressure
    p_int: float = 0.06       # chance of an interruption each step
    int_lo: float = 0.1
    int_hi: float = 0.35
    c_floor: float = 0.3
    capture: float = 0.9      # how much a raised ceiling suppresses interruptions
    terminal: float = 0.9     # the terminal condition: a_T >= terminal

    def replace(self, **kw):
        d = dict(self.__dict__)
        d.update(kw)
        return Params(**d)


@dataclass
class Histories:
    regime: str
    params: Params
    a: np.ndarray            # shape (M, T + 1)
    c: np.ndarray            # shape (M, T + 1)
    k: np.ndarray            # shape (M, T + 1)
    seed: int = 0
    extra: dict = field(default_factory=dict)

    def reached(self, threshold=None):
        thr = self.params.terminal if threshold is None else threshold
        return self.a[:, -1] >= thr


def simulate(regime, M=4000, params=None, seed=0):
    if regime not in REGIMES:
        raise ValueError("regime must be one of %s" % (REGIMES,))
    p = params or Params()
    rng = np.random.default_rng(seed)
    T = p.T
    a = np.empty((M, T + 1))
    c = np.empty((M, T + 1))
    k = np.zeros((M, T + 1))
    a[:, 0] = p.a0
    c[:, 0] = p.c0
    bench = np.full(M, p.delta + p.kappa * p.a0)
    # Draw all randomness up front so every regime sees the same shocks.
    noise = rng.standard_normal((M, T))
    u_hit = rng.random((M, T))
    size = rng.uniform(p.int_lo, p.int_hi, (M, T))
    for t in range(T):
        at, ct = a[:, t], c[:, t]
        adv = p.delta + p.kappa * at + p.sigma * noise[:, t]
        if regime == "external":
            eta = p.eta
        else:
            lead = np.clip((adv - bench) / p.sigma, 0.0, 3.0)
            eta = p.eta * (1.0 + p.lam * lead)
            bench = p.ema * bench + (1 - p.ema) * adv
        a_new = at + eta * at * (1 - at) * adv
        if regime == "self_mod":
            pressing = at >= ct - 0.02
            c_new = ct + p.rho * pressing * np.maximum(adv, 0.0)
            # The further the ceiling has been raised, the more the rules are
            # written by the system itself, and the rarer interruptions get.
            raised = np.clip((ct - p.c0) / (1.0 - p.c0), 0.0, 1.0)
            cut = u_hit[:, t] < p.p_int * (1.0 - p.capture * raised)
            c_new = np.where(cut, np.maximum(p.c_floor, c_new - size[:, t]), c_new)
            c_new = np.minimum(c_new, 1.0)
            k[:, t + 1] = k[:, t] + cut
        else:
            c_new = ct
            k[:, t + 1] = k[:, t]
        a[:, t + 1] = np.clip(np.minimum(a_new, c_new), 1e-6, 1.0)
        c[:, t + 1] = c_new
    return Histories(regime, p, a, c, k, seed)


def auc(score, label):
    """Area under the ROC curve, by ranks (ties get average rank)."""
    score = np.asarray(score, float)
    label = np.asarray(label, bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    s = score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return float((ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def teleology(h, threshold=None, step=5):
    """How much a history's past looks 'aimed' at its end.

    Returns, for times t = 0, step, 2*step, ...:
      gap   mean machinic share among histories that reach the terminal
            condition, minus the mean among those that do not
      auc   how well the share at time t alone sorts the two groups
            (0.5 is chance, 1.0 is perfect)
    plus the earliest time at which that sorting passes 0.8, and the mean
    number of interruptions in each group over the first quarter.
    """
    F = h.reached(threshold)
    T = h.params.T
    ts = np.arange(0, T + 1, step)
    out = {"reached": float(F.mean()), "n_reached": int(F.sum()), "t": ts.tolist()}
    if F.all() or (~F).all():
        out.update(gap=None, auc=None, readable_at=None, early_cuts=None)
        return out
    gap = h.a[F][:, ts].mean(0) - h.a[~F][:, ts].mean(0)
    aucs = [auc(h.a[:, t], F) for t in ts]
    readable = next((int(t) for t, v in zip(ts, aucs) if v >= 0.8), None)
    q = T // 4
    out.update(
        gap=[float(x) for x in gap],
        auc=[float(x) for x in aucs],
        readable_at=readable,
        early_cuts={"reached": float(h.k[F, q].mean()), "missed": float(h.k[~F, q].mean())},
    )
    return out


def summary(M=4000, seed=0, params=None):
    rows = []
    for r in REGIMES:
        h = simulate(r, M=M, params=params, seed=seed)
        tel = teleology(h)
        at_ceiling = h.a >= h.c - 0.01
        first = np.where(at_ceiling.any(1), at_ceiling.argmax(1), h.params.T + 1)
        rows.append({
            "regime": r,
            "median_steps_to_ceiling": float(np.median(first)),
            "reached": tel["reached"],
            "mean_final_share": float(h.a[:, -1].mean()),
            "mean_final_ceiling": float(h.c[:, -1].mean()),
            "readable_at": tel["readable_at"],
            "early_cuts": tel["early_cuts"],
        })
    return rows
