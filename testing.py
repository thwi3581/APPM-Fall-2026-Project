from solver import cg_solver
import numpy as np

rng = np.random.default_rng(5)
A = rng.random(size=(5000, 5000))
A = A + A.T # makes matrix non-positive definite
z = rng.normal(size=5000)

#expect error
result = cg_solver(A, z) # A is not positive definite
print(result)