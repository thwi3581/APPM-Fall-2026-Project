#metrics.py
import numpy as np

def analyze(results, trace_A_inv, epsilon, delta):
    M_max = results.shape[1]
    running_mean = np.cumsum(results, axis=1) / np.arange(1, M_max + 1)
    m = -1

    for i in range(running_mean.shape[1]):
        diffs = np.abs(running_mean[:, i] - trace_A_inv)
        if (np.mean(diffs <= np.abs(epsilon * trace_A_inv)) >= (1 - delta)):
            m = i + 1
            break

    return m

def count_bits(estimator_name, n):
    if estimator_name == 'gaussian':
        return 64 * n
    elif estimator_name == 'rademacher':
        return n
    elif estimator_name == 'unitvec':
        return np.ceil(np.log2(n))
    else:
        raise ValueError(f"Unknown estimator: {estimator_name}")