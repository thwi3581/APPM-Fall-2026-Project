#bounds.py
"""The paper's $A$ is our $A^{-1}$ in all three bounds."""
import numpy as np

def gaussian_bound(epsilon, delta):
    r"""Computes the theoretical bound on the number of samples sufficient for the Gaussian estimator to reach tolerance, as defined in Avron and Toledo's Theorem 5.2 as $M \geq 20 \epsilon^{-2} \ln(2 / \delta)$.
    
    Args:
        epsilon: The relative error threshold.
        delta: The allowed failure probability.

    Returns:
        The number of samples sufficient for the Gaussian estimator to reach tolerance.
    """
    return 20 / epsilon**2 * np.log(2 / delta)

def hutchinson_bound(epsilon, delta, n):
    r"""Computes the theoretical bound on the number of samples sufficient for the Hutchinson estimator to reach tolerance, as defined in Avron and Toledo's Theorem 7.1 as $M \geq 6 \epsilon^{-2} \ln(2 \text{rank}(A) / \delta)$.
    
    Args:
        epsilon: The relative error threshold.
        delta: The allowed failure probability.
        n: The rank of the matrix $A^{-1}$. As $A^{-1}$ is SPD, it has full rank, so n is the size of $A^{-1}$.

    Returns:
        The number of samples sufficient for the Hutchinson estimator to reach tolerance.
    """
    return 6 / epsilon**2 * np.log(2 * n / delta)

def unitvec_bound(epsilon, delta, diag):
    r"""Computes the theoretical bound on the number of samples sufficient for the unit vector estimator to reach tolerance, as defined in Avron and Toledo's Theorem 8.2 as $M \geq \frac{1}{2} \epsilon^{-2} \ln(\frac{2}{\delta}) r_D^2(A)$, where $r_D(A) = \frac{n \, \max_i(A_{ii})}{\tr(A)}$.
    
    Args:
        epsilon: The relative error threshold.
        delta: The allowed failure probability.
        diag: The diagonal of the matrix $A^{-1}$.

    Returns:
        The number of samples sufficient for the unit vector estimator to reach tolerance.
    """
    diag = np.asarray(diag)
    r_D = diag.size * diag.max() / diag.sum()
    return 0.5 * epsilon**(-2) * np.log(2 / delta) * r_D**2