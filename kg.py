import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def _make_solver(A):
    lu = spla.splu(A.tocsc())
    def solver(z):
        return float(z @ lu.solve(z))
    return solver


def gaussian_estimator(M, n, solver, rng):
    z = rng.normal(size=(M, n))
    samples = np.empty(M)
    for i in range(M):
        samples[i] = solver(z[i])
    return samples

def rademacher_estimator(M, n, solver, rng):
    z = 2 * rng.integers(0, 2, size=(M, n)) - 1
    samples = np.empty(M)
    for i in range(M):
        samples[i] = solver(z[i])
    return samples

# Could speed up if we get diag(A^(-1))
def unitvec_estimator(M, n, solver, rng):
    z = np.eye(n)[rng.integers(0, n, size=M)]
    samples = np.empty(M)
    for i in range(M):
        samples[i] = n * solver(z[i])
    return samples

def run_estimators(A, M, rng, tr_exact=None):
    n      = A.shape[0]
    solver = _make_solver(A)
 
    results = {}
    for name, fn in [("gaussian",   gaussian_estimator),
                     ("rademacher", rademacher_estimator),
                     ("unitvec",    unitvec_estimator)]:
        samples     = fn(M, n, solver, rng)
        cum_mean    = np.cumsum(samples) / np.arange(1, M + 1)
        entry       = {"samples": samples, "mean": cum_mean}
        if tr_exact is not None:
            entry["rel_err"] = np.abs(cum_mean - tr_exact) / abs(tr_exact)
        results[name] = entry
 
    return results

def make_mass_profile(N: int, kind: str = "uniform", **kwargs) -> np.ndarray:
    i_idx, j_idx = np.mgrid[0:N, 0:N]   # shape (N, N) each
 
    if kind == "uniform":
        m2 = float(kwargs.get("m2", 1.0))
        profile = np.full((N, N), m2, dtype=float)
 
    elif kind == "step":
        m2_low  = float(kwargs.get("m2_low",  0.1))
        m2_high = float(kwargs.get("m2_high", 2.0))
        frac    = float(kwargs.get("frac",    0.5))
        cutoff  = int(np.round(frac * N))
        profile = np.where(i_idx < cutoff, m2_high, m2_low).astype(float)
 
    elif kind == "linear":
        m2_low  = float(kwargs.get("m2_low",  0.1))
        m2_high = float(kwargs.get("m2_high", 2.0))
        profile = m2_low + (m2_high - m2_low) * i_idx / max(N - 1, 1)
        profile = profile.astype(float)
 
    else:
        raise ValueError(f"Unknown mass profile kind: '{kind}'. "
                         "Choose from: uniform, step, linear, sinusoidal, "
                         "random, gaussian_bump.")
 
    if np.any(profile <= 0):
        raise ValueError(
            f"Mass profile '{kind}' produced non-positive values "
            f"(min={profile.min():.4g}). Increase the background mass."
        )
 
    return profile
 
def make_kg_operator(N: int, mass_profile: np.ndarray) -> sp.csr_matrix:
    mass_profile = np.asarray(mass_profile, dtype=float)
    if mass_profile.shape != (N, N):
        raise ValueError(
            f"mass_profile shape {mass_profile.shape} does not match ({N},{N})."
        )
 
    n2 = N * N  # total number of sites

    # We use lil_matrix for convenient entry-by-entry assembly,
    # then convert to csr at the end.
    A = sp.lil_matrix((n2, n2), dtype=float)
 
    for i in range(N):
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

def exact_trace_uniform(N: int, m2: float) -> float:
    k = np.arange(N)
    cos_k = 2.0 * (1.0 - np.cos(2.0 * np.pi * k / N))
    lam = cos_k[:, None] + cos_k[None, :] + m2
    return float(np.sum(1.0 / lam))
 
def exact_trace_direct(N: int, mass_profile: np.ndarray,
                       fast: bool = True) -> float:
    import scipy.sparse.linalg as spla

    builder = make_kg_operator_fast if fast else make_kg_operator
    A = builder(N, mass_profile)
    lu = spla.splu(A.tocsc())
    n2 = N * N
    trace = 0.0
    e = np.zeros(n2)
    for k in range(n2):
        e[k] = 1.0
        x = lu.solve(e)
        trace += x[k]
        e[k] = 0.0
    return trace

if __name__ == "__main__":
    import scipy.sparse.linalg as spla

    N = 16
    rng = np.random.default_rng(42)
    M = 200
    print(f"=== Klein-Gordon operator demo (N={N}, lattice sites={N**2}) ===\n")

    # --- uniform mass 
    m2 = 1.0
    prof_uniform = make_mass_profile(N, "uniform", m2=m2)
    A_uniform    = make_kg_operator_fast(N, prof_uniform)

    tr_exact = exact_trace_uniform(N, m2)
    tr_diag  = exact_trace_direct(N, prof_uniform)
    res_uniform = run_estimators(A_uniform, M, rng, tr_exact=tr_exact)
    print(f"[Uniform m²={m2}]")
    print(f"  tr(A⁻¹) via Fourier : {tr_exact:.8f}")
    print(f"  tr(A⁻¹) via LU      : {tr_diag:.8f}")
    print(f"  Difference          : {abs(tr_exact - tr_diag):.2e}\n")
    for name, r in res_uniform.items():
        print(f"  {name:12s}  : estimate={r['mean'][-1]:.8f}  rel_err={r['rel_err'][-1]:.4e}")
    print()

    # --- step background 
    prof_step = make_mass_profile(N, "step", m2_low=0.5, m2_high=2.0, frac=0.5)
    A_step    = make_kg_operator_fast(N, prof_step)
    tr_step   = exact_trace_direct(N, prof_step)
    res_step = run_estimators(A_step, M, rng, tr_exact=tr_step)
    print(f"[Step background (m²_low=0.5, m²_high=2.0)]")
    print(f"  tr(A⁻¹) via LU : {tr_step:.8f}\n")
    for name, r in res_step.items():
        print(f"  {name:12s}  : estimate={r['mean'][-1]:.8f}  rel_err={r['rel_err'][-1]:.4e}")
    print()

    # --- linear background 
    prof_lin = make_mass_profile(N, "linear", m2_low=0.1, m2_high=2.0)
    A_lin    = make_kg_operator_fast(N, prof_lin)
    tr_lin   = exact_trace_direct(N, prof_lin)
    res_lin = run_estimators(A_lin, M, rng, tr_exact=tr_lin)
    print(f"[Linear background (m²_low=0.1, m²_high=2.0)]")
    print(f"  tr(A⁻¹) via LU : {tr_lin:.8f}\n")
    for name, r in res_lin.items():
        print(f"  {name:12s}  : estimate={r['mean'][-1]:.8f}  rel_err={r['rel_err'][-1]:.4e}")
    print()
