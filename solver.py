#solver.py
import numpy as np
from scipy.sparse.linalg import cg

class Solver:
    r"""Uses the conjugate gradient method to compute the quadratic form $z^T A^{-1} z$ for a given vector $z$. Tracks number of calls and iterations.

    Args:
        A: A sparse, symmetric positive definite $n \times n$ matrix.
        rtol: The relative tolerance for the CG solver, defined as $\|r_k\| \leq \text{rtol} \|z\|$, where $r_k$ is the residual at iteration $k$.
        maxiter: The maximum number of iterations for the CG solver. If None, defaults to $10 \, n$ (10 times the size of A).
    
    Attributes:
        calls: Number of times the solver has been called.
        total_iters: Total number of iterations across all calls.
        max_iters: Largest number of iterations seen in any one call.
    """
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
        x, info = cg(self.A, z, rtol=self.rtol, callback=self._count, maxiter=self.maxiter) # no x_0 is passed, so the scipy default of 0 is used
        if (info != 0): # counting a cg solve that didn't converge would bias the sample low
            raise ValueError("Solution failed to converge, make sure A is positive definite and symmetric, and maxiter wasn't hit")
        self.total_iters += self._current
        if self._current > self.max_iters:
            self.max_iters = self._current
        self.calls += 1
        return z @ x # here, cg returns x ~= A^{-1} z, so we compute z^T A^{-1} z ~= z^T x = z @ x

    @property
    def mean_iters(self): # computes the average number of iterations per call.
        return 0 if self.calls == 0 else self.total_iters / self.calls

    def _count(self, xk): # callback function for scipy's cg solver, each iteration cg calls this function and passes xk. Counting calls therefore counts iterations, and xk goes unused
        self._current += 1
