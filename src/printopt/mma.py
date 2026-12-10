"""The Method of Moving Asymptotes (Svanberg, 1987): how the optimizer takes a step.

Each step swaps the real problem for a simple one around the current design, built from the
values and slopes there: a convex approximation that every variable can be solved for on its
own. Its "asymptotes" are bounds that move in when the design oscillates (smaller, careful
steps) and out when it keeps going the same way (bigger steps).

There's one constraint here (volume or strength), so the simple problem comes down to
finding one Lagrange multiplier, which bisection does reliably.
"""

from __future__ import annotations

import numpy as np


class MMA:
    """Minimize f0(x) subject to g(x) <= 0, with lo <= x <= hi for every variable."""

    def __init__(self, n: int, lo: float = 0.0, hi: float = 1.0, move: float = 0.2,
                 asyinit: float = 0.5, asyincr: float = 1.2, asydecr: float = 0.7,
                 penalty: float = 1000.0):
        self.n = n
        self.lo, self.hi = float(lo), float(hi)
        self.move = move          # largest change of a variable in one step, share of hi - lo
        self.asyinit, self.asyincr, self.asydecr = asyinit, asyincr, asydecr
        # Cost of breaking the constraint in a step, for when it can't be met within the move
        # limits. Large, so it's only broken when there's no other way.
        self.penalty = penalty
        self.k = 0
        self._older = self._old = None
        self.low = self.upp = None

    def step(self, x, f0: float, df0, g: float, dg) -> np.ndarray:
        """The next design, from the objective f0 and the constraint g (want g <= 0) at x,
        with their slopes."""
        x = np.asarray(x, dtype=float)
        df0, dg = np.asarray(df0, dtype=float), np.asarray(dg, dtype=float)
        span = self.hi - self.lo
        self.k += 1
        if self.k <= 2 or self.low is None:
            low = x - self.asyinit * span
            upp = x + self.asyinit * span
        else:
            trend = (x - self._old) * (self._old - self._older)
            factor = np.where(trend > 0, self.asyincr, np.where(trend < 0, self.asydecr, 1.0))
            low = np.clip(x - factor * (self._old - self.low), x - 10 * span, x - 0.01 * span)
            upp = np.clip(x + factor * (self.upp - self._old), x + 0.01 * span, x + 10 * span)
        alpha = np.maximum.reduce([np.full_like(x, self.lo), low + 0.1 * (x - low), x - self.move * span])
        beta = np.minimum.reduce([np.full_like(x, self.hi), upp - 0.1 * (upp - x), x + self.move * span])

        ux, xl = upp - x, x - low
        small = 1e-5 / span

        def split(slope):
            up, down = np.maximum(slope, 0.0), np.maximum(-slope, 0.0)
            return ux ** 2 * (1.001 * up + 0.001 * down + small), xl ** 2 * (0.001 * up + 1.001 * down + small)

        p0, q0 = split(df0)
        p1, q1 = split(dg)
        # Approximation of g: sum(p1 / (upp - x) + q1 / (x - low)) - b, equal to g at x.
        b = float(np.sum(p1 / ux + q1 / xl)) - g

        def design(lam: float) -> np.ndarray:
            P, Q = np.sqrt(p0 + lam * p1), np.sqrt(q0 + lam * q1)
            return np.clip((P * low + Q * upp) / (P + Q), alpha, beta)

        def excess(lam: float) -> tuple[float, np.ndarray]:
            """How much the approximate constraint is broken at the best design for lam (less
            the slack the penalty buys). It falls as lam grows."""
            xn = design(lam)
            slack = max(0.0, lam - self.penalty)
            return float(np.sum(p1 / (upp - xn) + q1 / (xn - low))) - b - slack, xn

        value, new = excess(0.0)
        if value > 0.0:
            lo_lam, hi_lam = 0.0, 1.0
            while excess(hi_lam)[0] > 0.0 and hi_lam < 1e15:
                lo_lam, hi_lam = hi_lam, 2.0 * hi_lam
            for _ in range(200):
                mid = 0.5 * (lo_lam + hi_lam)
                if excess(mid)[0] > 0.0:
                    lo_lam = mid
                else:
                    hi_lam = mid
                if hi_lam - lo_lam <= 1e-12 * (1.0 + hi_lam):
                    break
            new = design(hi_lam)
        self._older, self._old = self._old, x.copy()
        if self._older is None:
            self._older = x.copy()
        self.low, self.upp = low, upp
        return new
