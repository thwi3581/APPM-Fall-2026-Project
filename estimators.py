#estimators.py
import numpy as np

def gaussian_estimator(M, rng, *, n, solver):
    r"""Draws M samples of $z_i \sim N(0, I_n)$ and computes the quadratic 
    form $z_i^T A^{-1} z_i$ for each sample. 
    This is the Gaussian estimator, §3.1.

    Args:
        M: Number of samples.
        rng: NumPy Generator unique for each trial.
        n: Size of A (A is $n \times n$, with $n = N^2$).
        solver: Function that returns the quadratic form $z^T A^{-1} z$ via 
            CG.

    Returns:
        M individual samples $z_i^T A^{-1} z_i$ with shape (M,).
    """
    z = rng.normal(size=(M, n))
    samples = np.empty(M)
    for i in range(M):
        samples[i] = solver(z[i])
    return samples

def rademacher_estimator(M, rng, *, n, solver):
    r"""Draws M samples of $z_i \sim \mathrm{Rademacher}$ and computes the quadratic 
    form $z_i^T A^{-1} z_i$ for each sample. 
    This is the Hutchinson estimator, §3.1.

    Args:
        M: Number of samples.
        rng: NumPy Generator unique for each trial.
        n: Size of A (A is $n \times n$, with $n = N^2$).
        solver: Function that returns the quadratic form $z^T A^{-1} z$ via 
            CG.

    Returns:
        M individual samples $z_i^T A^{-1} z_i$ with shape (M,).
    """
    z = 2 * rng.integers(0, 2, size=(M, n)) - 1
    samples = np.empty(M)
    for i in range(M):
        samples[i] = solver(z[i])
    return samples

def unitvec_estimator(M, rng, *, n, solver, diag=np.array([])):
    r"""Draws M samples of $z_i \sim \mathrm{Uniform}(e_1, e_2, ..., e_n)$ and computes 
    the quadratic form $n \, z_i^T A^{-1} z_i$ for each sample. As $z_i = e_k$ 
    makes $z_i^T A^{-1} z_i = (A^{-1})_{kk}$, we can instead sample the 
    diagonal of $A^{-1}$ if it is available. This allows us to speed up the 
    unit vector estimator, but it's important to note this would not work in 
    practice.
    This is the unit vector estimator, §3.1.

    Args:
        M: Number of samples.
        rng: NumPy Generator unique for each trial.
        n: Size of A (A is $n \times n$, with $n = N^2$).
        solver: Function that returns the quadratic form $z^T A^{-1} z$ via 
            CG.
        diag: precomputed array of the diagonal of $A^{-1}$. If left empty, the 
            function uses the solver instead.

    Returns:
        M individual samples $n \, z_i^T A^{-1} z_i$ with shape (M,).
    """
    if diag.size != 0:
        return n * diag[rng.integers(0, n, size=M)]
    z = np.eye(n)[rng.integers(0, n, size=M)]
    samples = np.empty(M)
    for i in range(M):
        samples[i] = n * solver(z[i])
    return samples
