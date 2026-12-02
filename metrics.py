#metrics.py
import numpy as np

def analyze(results, trace_A_inv, epsilon, delta):
    M_max = results.shape[1]
    running_mean = np.cumsum(results, axis=1) / np.arange(1, M_max + 1)
    M_star = 1

    for i in range(running_mean.shape[1] - 1, -1, -1): # finding the smallest M after which the bounds hold for all M
        diffs = np.abs(running_mean[:, i] - trace_A_inv)
        if (np.mean(diffs <= np.abs(epsilon * trace_A_inv)) < (1 - delta)):
            M_star = i + 2
            break

    if M_star == running_mean.shape[1] + 1:
        M_star = -1 # never converged

    return M_star

def count_bits(estimator_name, n):
    if estimator_name == 'gaussian':
        return 64 * n
    elif estimator_name == 'rademacher':
        return n
    elif estimator_name == 'unitvec':
        return np.ceil(np.log2(n))
    else:
        raise ValueError(f"Unknown estimator: {estimator_name}")