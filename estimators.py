#estimators.py
import numpy as np

def gaussian_estimator(M, n, solver, rng):
    z = rng.normal(size=(M, n))
    samples = np.empty(M)
    for i in range(M):
        samples[i] = solver(z[i])
    return samples

def rademacher_estimator(M, n, solver, rng):
    z = 2 * rng.integers(0, 2, size=(M, n)) - 1
    samples = np.empty(M)
    for i in range(M):
        samples[i] = solver(z[i])
    return samples

# Could speed up if we get diag(A^(-1))
def unitvec_estimator(M, n, solver, rng):
    z = np.eye(n)[rng.integers(0, n, size=M)]
    samples = np.empty(M)
    for i in range(M):
        samples[i] = n * solver(z[i])
    return samples
