#problem.py
"""Turns a Setting into a Problem, which contains everything one experiment needs. run_experiments.py builds each problem once, and reuses it for all three estimators. This file uses L for what the report calls N."""
from kg import make_mass_profile, make_kg_operator_fast, exact_trace_uniform, exact_trace_direct
from config import Setting
from dataclasses import dataclass
import scipy.sparse as sp
import numpy as np

@dataclass(frozen=True, eq=False) # frozen so nothing can be changed between estimator runs, eq=False as Python's == doesn't work well with NumPy arrays.
class Problem:
    r"""Defines the problem for a single experiment.

    Attributes:
        setting: The Setting that defines the problem.
        A: The $N^{2} \times N^{2}$ Klein-Gordon operator from §3.2.
        exact_trace: The true value of $\tr(A^{-1})$.
        profile: The mass profile used to build A. This array holds $m^2_{ij}$, not $m_{ij}$.
        diag: The diagonal of $A^{-1}$, what the unit vector estimator samples from.
        n: $n = N^2$, the size of A.
    """
    setting: Setting
    A: sp.csr_matrix
    exact_trace: float
    profile: np.ndarray
    diag: np.ndarray

    @property
    def n(self): return self.setting.L ** 2

def build_problem(setting: Setting) -> Problem:
    r"""Builds a Problem from a Setting. The exact trace is computed by the Fourier closed form when the mass is uniform, and a direct LU otherwise, as explained in §3.2.
    
    Args:
        setting: The Setting that defines the problem.

    Returns:
        A Problem object that contains all the information needed to run an experiment.
    """
    m2 = setting.m ** 2 # everything later uses m^2

    profile = make_mass_profile(setting.L, setting.profile, m2, setting.strength)
    operator = make_kg_operator_fast(setting.L, profile)

    if setting.strength == 0: # a step or linear profile at strength 0 is uniform
        exact_trace, diag = exact_trace_uniform(setting.L, m2)
    else:
        exact_trace, diag = exact_trace_direct(setting.L, profile)

    return Problem(setting=setting, A=operator, exact_trace=exact_trace, profile=profile, diag=diag)