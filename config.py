#config.py
from dataclasses import dataclass, replace
from kg import PROFILES

@dataclass(frozen=True)
class Setting:
    L: int
    m: float
    profile: str
    strength: float

    def __post_init__(self):
        if self.profile not in PROFILES:
            raise ValueError("profile must be one of the valid options")
        if self.m <= 0:
            raise ValueError("m must be positive")
        if self.L <= 0: # What's smallest sensible L?
            raise ValueError("L must be positive")
        if (self.strength >= 1 or self.strength < 0) and self.profile != "uniform":
            raise ValueError("strength must be between 0 and 1")
        if self.strength != 0 and self.profile == "uniform":
            raise ValueError("strength must be zero for a uniform profile")
        
    def id(self):
        return f"L{self.L}_m{self.m:g}_{self.profile}_s{self.strength:g}"

@dataclass
class RunConfig:
    trials: int = 1000
    M_max: int = 2000
    rtol: float = 1e-6
    root_seed: int = 5
    results_dir: str = 'results'

@dataclass(frozen=True)
class Sweep:
    name: str
    settings: tuple[Setting, ...]
    estimators: tuple[str, ...] = ("gaussian", "rademacher", "unitvec")

BASELINE = Setting( #DECIDE BASELINES
    L=32,
    m=0.5,
    profile="step", #switch to linear to run linear profile
    strength=0.5
    )

masses = [0.05, 0.1, 0.2, 0.5, 1, 2]
lattices = [16, 32, 64]
strengths = [0, 0.25, 0.5, 0.75, 0.9]
CONFIG = RunConfig()
SMOKE_SETTING = Setting(L=4, m=0.1, profile="uniform", strength=0)

SWEEPS = {"mass": Sweep(name="mass", settings=tuple(replace(BASELINE, m=elem) for elem in masses)),
          "grid": Sweep(name="grid", settings=tuple(replace(BASELINE, L=elem) for elem in lattices)),
          "background": Sweep(name="background", settings=tuple(replace(BASELINE, strength=elem) for elem in strengths)),
          "smoke": Sweep(name="smoke", settings=(SMOKE_SETTING,)),
          }