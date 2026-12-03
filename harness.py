#harness.py
import numpy as np
from tqdm import tqdm

def run(trials, M_max, estimator, ss):
    """Runs independent trials of a given estimator, M_max samples each. Spawns seeds so each trial gets its own child of ss, so trials are statistically independent and the whole run is reproducible from the SeedSequence.

    Args:
        trials: Number of independent trials to run.
        M_max: Number of samples to draw in each trial, the cap on M.
        estimator: Function that takes (M, rng) and returns M samples, everything other than M and rng is already filled in with functools.partial in run_experiments.py.
        ss: np.random.SeedSequence object for reproducibility.

    Returns:
        An array of shape (trials, M_max) containing the samples returned by the estimator.
    """
    seeds = ss.spawn(trials)
    results = np.empty((trials, M_max))

    for i in tqdm(range(trials)):
        results[i] = estimator(M_max, np.random.default_rng(seeds[i]))
    
    return results

