#solver.py
import numpy as np
from scipy.sparse.linalg import cg

class Solver:
    def __init__(self, A, rtol, maxiter=None):
        self.A = A
        self.rtol = rtol
        self.maxiter = maxiter

        self.calls = 0
        self.total_iters = 0
        self.max_iters = 0
        self._current = 0

    def __call__(self, z):
        self._current = 0
        x, info = cg(self.A, z, rtol=self.rtol, callback=self._count, maxiter=self.maxiter)
        if (info != 0):
            raise ValueError("Solution failed to converge, make sure A is positive definite and symmetric, and maxiter wasn't hit")
        self.total_iters += self._current
        if self._current > self.max_iters:
            self.max_iters = self._current
        self.calls += 1
        return z @ x

    @property
    def mean_iters(self):
        return 0 if self.calls == 0 else self.total_iters / self.calls

    def _count(self, xk):
        self._current += 1

# TODO: Find good rtol bounds