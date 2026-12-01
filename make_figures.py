import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, NullLocator
import numpy as np
import pandas as pd
from pathlib import Path
from config import BASELINE
from bounds import gaussian_bound, hutchinson_bound, unitvec_bound
from problem import build_problem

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

ax.set_xscale("log", base=2)
ax.set_xticks([16, 32, 64])
ax.xaxis.set_major_formatter(ScalarFormatter())
ax.xaxis.set_minor_locator(NullLocator())

ax.set_yscale("log", base=10)
ax.set_yticks([2, 4, 8, 16, 32])
ax.yaxis.set_major_formatter(ScalarFormatter())
ax.yaxis.set_minor_locator(NullLocator())

ax.set_xlabel("grid size, L")
ax.legend()
fig.savefig(OUT / "grid_size.pdf")

#fig 4 - bounds vs observed
fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 0.62 * TEXT_WIDTH), layout="constrained")

observed = df[np.isclose(df.delta, DELTA) & (df.setting_id == BASELINE.id())]
for estimator, style in STYLE.items():
    d = observed[observed.estimator == estimator]
    ax.plot(d["epsilon"], d["M"], linestyle="none", **style)

prob = build_problem(BASELINE)

eps = np.geomspace(0.01, 0.1, 200)
ax.plot(eps, gaussian_bound(eps, DELTA), color=STYLE["gaussian"]["color"], linestyle="--", label="Gaussian bound")
ax.plot(eps, hutchinson_bound(eps, DELTA, n=BASELINE.L**2), color=STYLE["rademacher"]["color"], linestyle="--", label="Hutchinson bound")
ax.plot(eps, unitvec_bound(eps, DELTA, diag=prob.diag), color=STYLE["unitvec"]["color"], linestyle="--", label="Unit vector bound")

ax.set_xscale("log", base=10)
ax.set_xticks([0.1, 0.05, 0.02, 0.01])
ax.xaxis.set_major_formatter(ScalarFormatter())
ax.xaxis.set_minor_locator(NullLocator())

ax.set_yscale("log", base=10)
ax.set_ylim(bottom=1)

ax.set_xlabel("relative error tolerance, ε")
ax.set_ylabel("samples needed, M")
ax.grid(True, alpha=0.3)
ax.legend()
fig.savefig(OUT / "bounds.pdf")

#fig 5 - error vs sample count
data_gaussian = dict(np.load("results/L32_m0.5_step_s0.5_gaussian.npz"))
data_rademacher = dict(np.load("results/L32_m0.5_step_s0.5_rademacher.npz"))
data_unitvec = dict(np.load("results/L32_m0.5_step_s0.5_unitvec.npz"))

M_max = data_gaussian["samples"].shape[1]
running_mean_gaussian = np.cumsum(data_gaussian["samples"], axis=1) / np.arange(1, M_max + 1)
running_mean_rademacher = np.cumsum(data_rademacher["samples"], axis=1) / np.arange(1, M_max + 1)
running_mean_unitvec = np.cumsum(data_unitvec["samples"], axis=1) / np.arange(1, M_max + 1)

rel_error_gaussian = np.abs(running_mean_gaussian - data_gaussian["exact_trace"]) / data_gaussian["exact_trace"]
rel_error_rademacher = np.abs(running_mean_rademacher - data_rademacher["exact_trace"]) / data_rademacher["exact_trace"]
rel_error_unitvec = np.abs(running_mean_unitvec - data_unitvec["exact_trace"]) / data_unitvec["exact_trace"]

err_q_gaussian = np.quantile(rel_error_gaussian, 1 - DELTA, axis=0, method="inverted_cdf")
err_q_rademacher = np.quantile(rel_error_rademacher, 1 - DELTA, axis=0, method="inverted_cdf")
err_q_unitvec = np.quantile(rel_error_unitvec, 1 - DELTA, axis=0, method="inverted_cdf")

fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 0.62 * TEXT_WIDTH), layout="constrained")

Ms = np.arange(1, M_max + 1)
for estimator, err_q in [("gaussian", err_q_gaussian), ("rademacher", err_q_rademacher), ("unitvec", err_q_unitvec)]:
    ax.plot(Ms, err_q[:M_max], color=STYLE[estimator]["color"], label=STYLE[estimator]["label"])
ax.axhline(EPSILON, color="black", linestyle="--", label="ε = 0.05")

ax.plot(Ms, err_q_gaussian[10 - 1] * np.sqrt(10 / Ms), color="gray", label=r"$\propto M^{-1/2}$")

ax.set_xscale("log", base=10)
ax.set_xticks([1, 10, 100, 1000])
ax.xaxis.set_major_formatter(ScalarFormatter())
ax.xaxis.set_minor_locator(NullLocator())

ax.set_yscale("log", base=10)
ax.set_yticks([0.1, 0.05, 0.02, 0.01, 0.005, 0.002])
ax.yaxis.set_major_formatter(ScalarFormatter())
ax.yaxis.set_minor_locator(NullLocator())  

ax.set_xlabel("samples, M")
ax.set_ylabel("relative error")
ax.grid(True, alpha=0.3)
ax.legend()
fig.savefig(OUT / "error_vs_samples.pdf")
