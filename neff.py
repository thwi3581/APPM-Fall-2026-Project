import numpy as np, scipy.sparse as sp

def build_A(N, m, alpha, profile):
    i = np.arange(N)[:, None] * np.ones((1, N))
    f = {'linear': -1 + 2*i/(N-1),
         'step':   np.where(i < N/2, 1.0, -1.0)}[profile]
    m2 = m**2 * (1 + alpha*f)
    S = sp.diags([1., 1.], [1, -1], (N, N)).tolil()
    S[0, N-1] = 1; S[N-1, 0] = 1                     # periodic boundary
    L = sp.kron(sp.identity(N), S) + sp.kron(S, sp.identity(N))
    return (sp.diags(4 + m2.ravel()) - L).toarray()

for N, m in [(32,0.05),(32,0.1),(32,0.2),(32,0.5),(32,1),(32,2),(16,0.5),(64,0.5)]:
    w = 1 / np.linalg.eigvalsh(build_A(N, m, 0.5, 'step'))   # mode weights 1/lambda
    n_eff = w.sum()**2 / (w**2).sum()
    print(f"N={N} m={m}: n_eff={n_eff:.1f} ({n_eff/N**2:.1%} of n), "
          f"lowest-mode share={w.max()/w.sum():.1%}")
