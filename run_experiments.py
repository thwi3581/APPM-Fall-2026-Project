import numpy as np
import functools
import zlib
import argparse
import dataclasses
from solver import Solver
from pathlib import Path
from estimators import gaussian_estimator, rademacher_estimator, unitvec_estimator
from harness import run
from config import SWEEPS, CONFIG
from problem import build_problem

ESTIMATORS = {
    "gaussian": gaussian_estimator,
    "rademacher": rademacher_estimator,
    "unitvec": unitvec_estimator
}

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweeps", default=["mass", "grid", "background"], nargs="+", choices=list(SWEEPS))
    parser.add_argument("--trials", type=int, default=CONFIG.trials)
    parser.add_argument("--M-max", type=int, default=CONFIG.M_max)
    parser.add_argument("--results-dir", type=str, default=CONFIG.results_dir)
    return parser.parse_args()

def main(cfg, sweeps):
    print(f"CONFIG: {cfg}")
    print(f"SWEEPS: {sweeps}")

    Path(cfg.results_dir).mkdir(parents=True, exist_ok=True)

    for sweep in sweeps:
        print(f"---------- Running sweep {sweep} ----------")
        for setting in SWEEPS[sweep].settings:
            print(f"Running with setting id: {setting.id()}")
            problem = None
            for estimator_name in SWEEPS[sweep].estimators:
                print(f"{estimator_name} estimator:")
                if Path(f"{cfg.results_dir}/{setting.id()}_{estimator_name}.npz").exists():
                    print(f"Results already exists for this setting & estimator, skipping ...")
                    continue
                if problem is None:
                    problem = build_problem(setting)
                solver = Solver(problem.A, cfg.rtol)
                if estimator_name == "unitvec":
                    estimator = functools.partial(ESTIMATORS[estimator_name], n=problem.n, solver=solver, diag=problem.diag)
                else:                    
                    estimator = functools.partial(ESTIMATORS[estimator_name], n=problem.n, solver=solver)
                ss = np.random.SeedSequence([cfg.root_seed, zlib.crc32(setting.id().encode()), zlib.crc32(estimator_name.encode())])
                np.savez(f"{cfg.results_dir}/in_progress_{setting.id()}_{estimator_name}.npz",
                            samples=run(cfg.trials, cfg.M_max, estimator, ss), 
                            exact_trace=problem.exact_trace,
                            cg_mean_iters=solver.mean_iters,
                            cg_max_iters=solver.max_iters,
                            rtol=solver.rtol,
                            L=setting.L,
                            m=setting.m,
                            profile=setting.profile,
                            strength=setting.strength,
                            trials=cfg.trials,
                            M_max=cfg.M_max,
                            setting_id=setting.id())
                Path(f"{cfg.results_dir}/in_progress_{setting.id()}_{estimator_name}.npz").rename(f"{cfg.results_dir}/{setting.id()}_{estimator_name}.npz")

if __name__ == "__main__":
    args = parse_args()
    cfg = dataclasses.replace(CONFIG, 
                              trials=args.trials,
                              M_max=args.M_max,
                              results_dir=args.results_dir)
    main(cfg, args.sweeps)

