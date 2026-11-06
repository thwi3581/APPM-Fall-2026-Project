from solver import cg_solver
import numpy as np

rng = np.random.default_rng(5)
B = rng.random((5, 5))
A = B.T @ B
A += np.eye(5) * 1e-6
z = rng.normal(size=5)

print(cg_solver(A, z))
print(z @ np.linalg.solve(A, z))