#harness.py
import numpy as np
from tqdm import tqdm


def harness(trials, M_max, epsilon, delta, estimator, ss):
    seeds = ss.spawn(trials)
    results = np.empty(trials, M_max)

    for i in tqdm(range(trials)):
        results[i] = estimator(M_max, np.random.default_rng(seeds[i]))

    trace_A = 0
    running_mean = np.cumsum(results, axis=1) / np.arange(1, M_max + 1)

    m = -1
    for i in range(running_mean.shape(1)):
        diffs = np.abs(running_mean[:, i] - trace_A)
        if (np.mean(diffs < np.abs(epsilon * trace_A)) >= (1 - delta)):
            m = i + 1
            break

    return m

