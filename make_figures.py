import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, NullLocator
import numpy as np
import pandas as pd
from pathlib import Path
from config import BASELINE

df = pd.read_csv("results.csv")
OUT = Path("figures")
OUT.mkdir(exist_ok=True)

EPSILON, DELTA = 0.05, 0.05
M_MAX = 2000

STYLE = {
    "gaussian":   dict(color="blue", marker="o", label="Gaussian"),
    "rademacher": dict(color="red", marker="s", label="Hutchinson"),
    "unitvec":    dict(color="green", marker="^", label="Unit vector"),
}
TEXT_WIDTH = 6.5
plt.rcParams.update({
    "font.size" : 10,
    "axes.labelsize" : 10,
    "xtick.labelsize" : 9,
    "ytick.labelsize" : 9, 
    "legend.fontsize" : 10
})

def select_constants(profile, **fixed):
    constants = df[np.isclose(df.epsilon, EPSILON)
                   & np.isclose(df.delta, DELTA)
                   & (df.profile == profile)]
    for key, value in fixed.items():
        constants = constants[constants[key] == value]
    return constants

def plot_estimators(ax, constants, x):
    for estimator, style in STYLE.items():
        d = constants[constants.estimator == estimator].sort_values(x)
        ax.plot(d[x], d["M"], **style)
        not_converged = d[d["M"].isna()]
        no_label = {k: v for k, v in style.items() if k != "label"}
        ax.plot(not_converged[x], M_MAX * np.ones(len(not_converged)), markerfacecolor="none", linestyle="none", **no_label)
    ax.set_yscale("log")
    ax.set_ylabel("samples needed, M")
    ax.grid(True, alpha=0.3)

#fig 1 - mass sweep
fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 0.62 * TEXT_WIDTH), layout="constrained")
plot_estimators(ax, select_constants("step", L=BASELINE.L, strength=BASELINE.strength), x="mass")

ax.set_xscale("log", base=10)
ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2])
ax.xaxis.set_major_formatter(ScalarFormatter())
ax.xaxis.set_minor_locator(NullLocator())

ax.set_yscale("log", base=10)
ax.set_yticks([1, 10, 100, 1000])
ax.yaxis.set_major_formatter(ScalarFormatter())
ax.yaxis.set_minor_locator(NullLocator())

ax.set_xlabel("mass, m")
ax.legend()
fig.savefig(OUT / "mass_sweep.pdf")

#fig 2 - background for step vs. linear
fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 0.4 * TEXT_WIDTH), layout="constrained", sharey=True)
for ax, profile in zip(axes, ["step", "linear"]):
    plot_estimators(ax, select_constants(profile, L=BASELINE.L, mass=BASELINE.m), x="strength")
    ax.set_title(profile)
    ax.set_xlabel("background strength, s")

ax.set_yscale("log", base=10)
ax.set_yticks([1, 10, 100])
ax.yaxis.set_major_formatter(ScalarFormatter())
ax.yaxis.set_minor_locator(NullLocator())
    
axes[0].legend()
axes[1].set_ylabel("")
fig.savefig(OUT / "background.pdf")

#fig 3 - grid size
fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 0.62 * TEXT_WIDTH), layout="constrained")
plot_estimators(ax, select_constants("step", mass=BASELINE.m, strength=BASELINE.strength), x="L")

ax.set_xscale("log", base=10)
ax.set_xticks([16, 32, 64])
ax.xaxis.set_major_formatter(ScalarFormatter())
ax.xaxis.set_minor_locator(NullLocator())

ax.set_yscale("log", base=2)
ax.set_yticks([2, 4, 8, 16, 32])
ax.yaxis.set_major_formatter(ScalarFormatter())
ax.yaxis.set_minor_locator(NullLocator())

ax.set_xlabel("grid size, L")
ax.legend()
fig.savefig(OUT / "grid_size.pdf")