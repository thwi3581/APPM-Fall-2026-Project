import numpy as np
import functools
from solver import cg_solver
from estimators import gaussian_estimator, rademacher_estimator, unitvec_estimator
from harness import run

def main():
    pass

import config
for name, sw in config.SWEEPS.items():
    print(name, [s.id() for s in sw.settings])