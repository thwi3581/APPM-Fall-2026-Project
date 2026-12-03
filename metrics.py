#metrics.py
import numpy as np

def analyze(results, trace_A_inv, epsilon, delta):
    r"""Computes the smallest number of samples $M^*$ such that for every $M' \geq M$, at least a fraction $1-\delta$ of the trials have relative error $\leq \epsilon$, as defined in §4.1. 
    
    Args:
        results: Array of shape (trials, M_max) containing samples returned by the estimator functions.
        trace_A_inv: The true value of $\tr(A^{-1})$.
        epsilon: The relative error threshold.
        delta: The allowed failure probability.
        
    Returns:
        An integer $M^*$ as defined above. If the $(\epsilon, \delta)$ condition still isn't met after a capped number of samples (M_max), $M^*$ is -1.
    """
    M_max = results.shape[1]
    running_mean = np.cumsum(results, axis=1) / np.arange(1, M_max + 1)
    M_star = 1

    for i in range(running_mean.shape[1] - 1, -1, -1): # the first failing column found from the end determines M_star
        diffs = np.abs(running_mean[:, i] - trace_A_inv)
        if (np.mean(diffs <= np.abs(epsilon * trace_A_inv)) < (1 - delta)):
            M_star = i + 2 # +2 because we want the M right after the last failure, and i is 0-indexed
            break

    if M_star == running_mean.shape[1] + 1:
        M_star = -1

    return M_star

def count_bits(estimator_name, n):
    r"""Computes the theoretical number of random bits per sample needed to estimate $\tr(A^{-1})$ with the given estimator, as derived in Appendix B.
    
    Args:
        estimator_name: Name of the estimator, one of "gaussian", "rademacher", or "unitvec".
        n: Size of A (A is $n \times n$, with $n = N^2$).

    Returns:
        The number of random bits per sample needed to estimate $\tr(A^{-1})$ with the given estimator.
    """
    if estimator_name == 'gaussian':
        return 64 * n # assumes a 64-bit float is used to generate each entry of the Gaussian vector
    elif estimator_name == 'rademacher':
        return n # only a single bit is needed to generate a positive or negative random value for each entry
    elif estimator_name == 'unitvec':
        return int(np.ceil(np.log2(n))) # one uniform index out of n
    else:
        raise ValueError(f"Unknown estimator: {estimator_name}")