#estimators.py
import numpy as np

def gaussian_estimator(M, rng, *, n, solver):
    z = rng.normal(size=(M, n))
    samples = np.empty(M)
    for i in range(M):
        samples[i] = solver(z[i])
    return samples

def rademacher_estimator(M, rng, *, n, solver):
    z = 2 * rng.integers(0, 2, size=(M, n)) - 1
    samples = np.empty(M)
    for i in range(M):
        samples[i] = solver(z[i])
    return samples

def unitvec_estimator(M, rng, *, n, solver, diag=np.array([])):
    if diag.size != 0:
        return n * diag[rng.integers(0, n, size=M)]
    z = np.eye(n)[rng.integers(0, n, size=M)]
    samples = np.empty(M)
    for i in range(M):
        samples[i] = n * solver(z[i])
    return samples
