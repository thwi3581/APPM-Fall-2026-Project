#solver.py
import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

def cg_solver(A, z, rtol=1e-5):
    x, info = cg(A, z, rtol=rtol) # We use cg as A is sparse and symmetric positive-definite
    if (info != 0):
        raise ValueError("Solution failed to converge, make sure A is positive definite and symmetric")
    return z @ x

# TODO: Find good rtol bounds, track number of iterations