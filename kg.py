import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

PROFILES = ("uniform", "step", "linear") # ------------------------------------------------- Mass profile names

def make_mass_profile(N: int, kind: str, m2_mean: float, strength: float) -> np.ndarray: # ------ mass background production function
    #validation
    if strength >= 1 or strength < 0:
        raise ValueError("strength must be between 0 and 1")
    if m2_mean <= 0:
        raise ValueError("m2_mean must be positive")
    
    i_idx, j_idx = np.mgrid[0:N, 0:N]   # shape (N, N) each
 
    if kind == "uniform": # ----------------------------------- Uniform mass profile
        f = np.zeros((N, N), dtype=float)
 
    elif kind == "step": # ------------------------------------ Step mass profile
        f = np.where(i_idx < N // 2, 1, -1).astype(float)
 
    elif kind == "linear": # ---------------------------------- Linear mass profile
        f = -1 + (2) * i_idx / max(N - 1, 1)
        f = f.astype(float)
 
    else:
        raise ValueError(f"Unknown mass profile kind: '{kind}'. "
                         "Choose from: uniform, step, linear.")

    profile = m2_mean * (1 + strength * f) # -------------------------- Build mass profile on lattice
 
    if np.any(profile <= 0):
        raise ValueError(
            f"Mass profile '{kind}' produced non-positive values "
            f"(min={profile.min():.4g}). Increase the background mass."
        )
 
    return profile
 
def make_kg_operator(N: int, mass_profile: np.ndarray) -> sp.csr_matrix: # --------- Build KG operator function
    mass_profile = np.asarray(mass_profile, dtype=float)
    if mass_profile.shape != (N, N):
        raise ValueError(
            f"mass_profile shape {mass_profile.shape} does not match ({N},{N})."
        )
 
    n2 = N * N  # total number of sites # ------------------------Number of lattice sites

    # We use lil_matrix for convenient entry-by-entry assembly,
    # then convert to csr at the end.
    A = sp.lil_matrix((n2, n2), dtype=float) # ------------------- Matrix framework
 
    for i in range(N): # ----------------------------------------- Matrix element calculation using the Klein Gordon equation
        for j in range(N):
            s = i * N + j
            A[s, s] = 4.0 + mass_profile[i, j]
            neighbors = [
                ((i + 1) % N) * N + j,
                ((i - 1) % N) * N + j,
                i * N + (j + 1) % N,
                i * N + (j - 1) % N,
            ]
            for nb in neighbors:
                A[s, nb] -= 1.0
 
    return A.tocsr()
 
def make_kg_operator_fast(N: int, mass_profile: np.ndarray) -> sp.csr_matrix:
    mass_profile = np.asarray(mass_profile, dtype=float)
    if mass_profile.shape != (N, N):
        raise ValueError(
            f"mass_profile shape {mass_profile.shape} does not match ({N},{N})."
        )
 
    n2  = N * N
    idx = np.arange(n2)
 
    diag_vals = (4.0 + mass_profile.ravel())
    rows_d    = idx
    cols_d    = idx
 
    I, J = np.unravel_index(idx, (N, N))
 
    right = np.ravel_multi_index(((I + 1) % N, J), (N, N))
    left  = np.ravel_multi_index(((I - 1) % N, J), (N, N))
    up    = np.ravel_multi_index((I, (J + 1) % N), (N, N))
    down  = np.ravel_multi_index((I, (J - 1) % N), (N, N))
 
    off_rows = np.tile(idx, 4)
    off_cols = np.concatenate([right, left, up, down])
    off_vals = np.full(4 * n2, -1.0)

    all_rows = np.concatenate([rows_d, off_rows])
    all_cols = np.concatenate([cols_d, off_cols])
    all_vals = np.concatenate([diag_vals, off_vals])

    A = sp.csr_matrix((all_vals, (all_rows, all_cols)), shape=(n2, n2))
    return A

def exact_trace_uniform(N: int, m2: float) -> tuple[float, np.ndarray]: # -------- Exact trace computation for validation in the uniform mass profiles
    k = np.arange(N)
    cos_k = 2.0 * (1.0 - np.cos(2.0 * np.pi * k / N))
    lam = cos_k[:, None] + cos_k[None, :] + m2
    return float(np.sum(1.0 / lam)), (float(np.sum(1.0 / lam)) / (N ** 2)) * np.ones(N ** 2)
 
def exact_trace_direct(N: int, mass_profile: np.ndarray, # -------------- Exact trace computation for linear and step mass profiles
                       fast: bool = True) -> tuple[float, np.ndarray]:

    builder = make_kg_operator_fast if fast else make_kg_operator # ------------ Full KG operator constructor
    A = builder(N, mass_profile)
    lu = spla.splu(A.tocsc())
    n2 = N * N
    e = np.zeros(n2)
    diag = np.empty(n2)
    for k in range(n2):
        e[k] = 1.0
        x = lu.solve(e)
        diag[k] = x[k]
        e[k] = 0.0
    return diag.sum(), diag
