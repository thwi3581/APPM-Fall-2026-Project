#harness.py
import numpy as np
from tqdm import tqdm


def run(trials, M_max, estimator, ss):
    seeds = ss.spawn(trials)
    results = np.empty((trials, M_max))

    for i in tqdm(range(trials)):
        results[i] = estimator(M_max, np.random.default_rng(seeds[i]))
    
    return results

