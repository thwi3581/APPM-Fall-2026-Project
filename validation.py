r"""Checks that the exact trace given by the Fourier formula matches the exact trace found with LU factorization agree to within rounding error (about $10^{-13}$). If the LU method gives a correct result on uniform masses, it can be safely applied to the step and linear profiles, as LU never assumes the mass is uniform. Agreement also checks that the operator is built correctly.
spread tests whether the diagonal of $A^{-1}$ is constant for a uniform mass, which implies every sample $n \, (A^{-1})_{kk}$ equals the trace exactly, so the unit-vector estimator would be exact at $\alpha = 0$
"""
from kg import make_mass_profile, exact_trace_uniform, exact_trace_direct

N = 32 # baseline grid size

for m in [0.05, 0.5, 2]: # range of masses covering the sweep's range
    m2 = m**2

    tr_F, _ = exact_trace_uniform(N, m2)

    mass = make_mass_profile(N, "uniform", m2, 0) # mass holds m^2_ij, not m_ij
    tr_LU, diag = exact_trace_direct(N, mass)

    rel_diff = abs(tr_F - tr_LU) / tr_F
    spread = (diag.max() - diag.min()) / diag.mean()

    print(f"m = {m}")
    print(f"  tr_F    = {tr_F:.10g}")
    print(f"  tr_LU   = {tr_LU:.10g}")
    print(f"  rel diff = {rel_diff:.3e}")
    print(f"  diag spread = {spread:.3e}")
