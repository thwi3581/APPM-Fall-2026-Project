#problem.py
from kg import make_mass_profile, make_kg_operator_fast, exact_trace_uniform, exact_trace_direct
from config import Setting
from dataclasses import dataclass
import scipy.sparse as sp
import numpy as np

@dataclass(frozen=True, eq=False)
class Problem:
    setting: Setting
    A: sp.csr_matrix
    exact_trace: float
    profile: np.ndarray
    diag: np.ndarray

    @property
    def n(self): return self.setting.L ** 2

def build_problem(setting: Setting):
    m2 = setting.m ** 2

    profile = make_mass_profile(setting.L, setting.profile, m2, setting.strength)
    operator = make_kg_operator_fast(setting.L, profile)

    if setting.strength == 0:
        exact_trace, diag = exact_trace_uniform(setting.L, m2)
    else:
        exact_trace, diag = exact_trace_direct(setting.L, profile)

    return Problem(setting=setting, A=operator, exact_trace=exact_trace, profile=profile, diag=diag)