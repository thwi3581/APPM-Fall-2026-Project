#test_solver.py
from solver import Solver
import numpy as np
import pytest

def test_identity():
    #given
    rng = np.random.default_rng(5)
    A = np.eye(20)
    z = rng.normal(size=20)
    solver = Solver(A=A, rtol=1e-6)

    #when
    result = solver(z)

    #expect
    assert np.allclose(result, z @ z)

def test_diagonal():
    #given
    A = np.array([[3, 0, 0],
                   [0, 2, 0],
                   [0, 0, 1]])
    z = np.array([1, 1, 1])
    solver = Solver(A=A, rtol=1e-6)

    #when
    result = solver(z)

    #expect
    x = 11/6
    assert np.allclose(result, x)

def test_spd():
    #given
    rng = np.random.default_rng(5)
    A = rng.normal(size=(10, 10))
    B = A.T @ A + 1e-6 * np.eye(10) # small shift guarantees positive definiteness
    z = rng.normal(size=10)
    solver = Solver(A=B, rtol=1e-6)

    #when
    result = solver(z)

    #expect
    x = z.T @ np.linalg.inv(B) @ z
    assert np.allclose(result, x)

def test_below_truth():
    #given
    rng = np.random.default_rng(5)
    Q = np.linalg.qr(rng.normal(size=(100, 100)))[0]
    A = Q @ np.diag(np.linspace(1, 101, 100)) @ Q.T #constructs spd, with a wide spread of eigenvalues to make it hard for CG to solve
    z = rng.normal(size=100)

    atol = 1e-8 # replicates np.allclose logic later
    rtol = 1e-5

    solver = Solver(A=A, rtol=1e-1) # stop early, to see what non-exact convergence looks like

    #when
    result = solver(z) 

    #expect
    x = z.T @ np.linalg.inv(A) @ z
    assert result <= x + atol + rtol * np.abs(x), "cg overshot the truth"
    assert x - result > atol + rtol * np.abs(x), "cg converged too far, test can't detect direction" # make sure cg did stop early

def test_failure():
    #given
    rng = np.random.default_rng(5)
    A = rng.random(size=(50, 50))
    z = rng.normal(size=50)
    solver = Solver(A=A, rtol=1e-6, maxiter=1)

    #expect
    with pytest.raises(ValueError, match="failed to converge"):
        result = solver(z)

def test_counting():
    #given
    rng = np.random.default_rng(5)
    Q = np.linalg.qr(rng.normal(size=(100, 100)))[0]
    A = Q @ np.diag(np.linspace(1, 101, 100)) @ Q.T
    z1 = rng.normal(size=100)
    z2 = rng.normal(size=100)
    z3 = rng.normal(size=100)

    solver = Solver(A=A, rtol=1e-6)

    #when
    result1 = solver(z1)
    result2 = solver(z2)
    result3 = solver(z3)

    #expect
    assert solver.calls == 3
    assert solver.total_iters > 0
    assert solver.mean_iters <= solver.max_iters <= solver.total_iters
