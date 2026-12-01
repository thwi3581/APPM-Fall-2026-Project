from kg import make_mass_profile, exact_trace_uniform, exact_trace_direct

N = 32

for m in [0.05, 0.5, 2]:
    m2 = m**2

    tr_F, _ = exact_trace_uniform(N, m2)

    mass = make_mass_profile(N, "uniform", m2, 0)
    tr_LU, diag = exact_trace_direct(N, mass)

    rel_diff = abs(tr_F - tr_LU) / tr_F
    spread = (diag.max() - diag.min()) / diag.mean()

    print(f"m = {m}")
    print(f"  tr_F    = {tr_F:.10g}")
    print(f"  tr_LU   = {tr_LU:.10g}")
    print(f"  rel diff = {rel_diff:.3e}")
    print(f"  diag spread = {spread:.3e}")
