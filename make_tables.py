import numpy as np
import pandas as pd
from config import BASELINE
from pathlib import Path

EPSILON, DELTA = 0.05, 0.05
df = pd.read_csv("results.csv")

OUT = Path("tables")
OUT.mkdir(exist_ok=True)

def select_constants(profile, **fixed):
    constants = df[(df.profile == profile)]
    for key, value in fixed.items():
        if key in ["epsilon", "delta"]:
            constants = constants[np.isclose(constants[key], value)]
        else:
            constants = constants[constants[key] == value]
    return constants

#table 1 - random bits
reduced_table = select_constants("step", epsilon=EPSILON, delta=DELTA, mass=BASELINE.m, L=BASELINE.L, strength=BASELINE.strength)
reduced_table = reduced_table.replace({"estimator": {"gaussian": "Gaussian", "rademacher": "Hutchinson", "unitvec": "Unit vector"}})
reduced_table = reduced_table[["estimator", "random_bits", "M", "total_bits"]]
reduced_table = reduced_table.sort_values("estimator")
reduced_table['Bits per sample'] = [r"$64n$", r"$n$", r"$\lceil \log_2 n \rceil$"]
reduced_table = reduced_table.rename(columns={"estimator": "Estimator", "random_bits": "Bits per sample ($n = 1024$)", "M": "Samples needed, $M$", "total_bits": "Total random bits"})
reduced_table = reduced_table.set_index("Estimator")
reduced_table = reduced_table.rename_axis(index=None, columns="Estimator")
reduced_table = reduced_table[["Bits per sample", "Bits per sample ($n = 1024$)", "Samples needed, $M$", "Total random bits"]]

with open(OUT / "random_bits.tex", "w") as file:
    file.write(reduced_table.style.format(precision=0, thousands=",").to_latex(
        hrules=True,
        column_format="lcrrr"
    ))

#table 2 - M across epsilon, delta pairs
reduced_table = select_constants("step", mass=BASELINE.m, L=BASELINE.L, strength=BASELINE.strength)
reduced_table = reduced_table.replace({"estimator": {"gaussian": "G", "rademacher": "H", "unitvec": "U"}})
reduced_table = reduced_table.pivot(index="epsilon", columns=["delta", "estimator"], values="M")
reduced_table = reduced_table.sort_index(ascending=False)
cols = pd.MultiIndex.from_product([[0.1, 0.05, 0.01], ["G", "H", "U"]])
reduced_table = reduced_table.reindex(columns=cols)
reduced_table = reduced_table.rename(columns=lambda d: rf"$\delta = {d:g}$", level=0)
reduced_table = reduced_table.rename_axis(index=None, columns=[None, r"$\varepsilon$"])

with open(OUT / "M_grid.tex", "w") as file:
    file.write(reduced_table.style.format(precision=0, thousands=",")
        .format_index("{:g}", axis=0)
        .to_latex(
            hrules=True,
            multicol_align="c",
            column_format="l" + "r" * 9,
    ))
