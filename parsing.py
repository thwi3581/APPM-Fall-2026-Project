import numpy as np
import pandas as pd
from metrics import analyze, count_bits
from tqdm import tqdm
from pathlib import Path

EPSILON = np.array([0.1, 0.05, 0.02, 0.01])
DELTA = np.array([0.1, 0.05, 0.01]) # 0.01 is especially noisy, talk abt if we should include it

arrays = []
path = Path("results")

for file in sorted(path.glob("*.npz")):
        temp, estimator = file.stem.rsplit("_", 1)
        arr = dict(np.load(file))
        arr["estimator"] = estimator
        arrays.append(arr)
rows = []

for array in tqdm(arrays):
    for epsilon in EPSILON:
        for delta in DELTA:
            M = analyze(array['samples'], array['exact_trace'], epsilon, delta)
            M = M if M != -1 else None
            dict = {"index": f"{array['setting_id']}_{array["estimator"]}_{epsilon}_{delta}",
                    "estimator": array['estimator'],
                    "epsilon": epsilon,
                    "delta": delta,
                    "M": M if M != -1 else None,
                    "failed_convergence": True if M is None else False,
                    "exact_trace": array['exact_trace'],
                    "setting_id": array['setting_id'],
                    "L": array['L'],
                    "n": array['L'] ** 2,
                    "mass": array['m'],
                    "profile": array['profile'],
                    "strength": array['strength'],
                    "random_bits": count_bits(array['estimator'], array['L'] ** 2),
                    "total_bits": M * count_bits(array['estimator'], array['L'] ** 2) if M is not None else None,
                    "CG_mean_iters": array['cg_mean_iters'] if array['cg_mean_iters'] != 0 else None,
                    "CG_total_iters": array['cg_mean_iters'] * M if M is not None and array['cg_mean_iters'] != 0 else None,
                    }
            rows.append(dict)

df = pd.DataFrame(rows)
with open('results.csv', 'w') as f:
    df.to_csv(f, index=False)
