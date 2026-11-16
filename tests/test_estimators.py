#test_estimator.py
from estimators import gaussian_estimator, rademacher_estimator, unitvec_estimator
import numpy as np
import pytest
import functools

def fake_solver(A, z):
    return z.T @ np.linalg.inv(A) @ z



def test_shape():
    #given
    rng = np.random.default_rng(5)
    A = rng.normal(size=(10, 10))
    solver = functools.partial(fake_solver, A)
    
    #when
    samples_g = gaussian_estimator(20, rng, n=10, solver=solver)
    samples_r = rademacher_estimator(20, rng, n=10, solver=solver)
    samples_u = unitvec_estimator(20, rng, n=10, solver=solver)

    #expect
    assert samples_g.shape == (20,), "Gaussian shape incorrect"
    assert samples_r.shape == (20,), "Rademacher shape incorrect"
    assert samples_u.shape == (20,), "Unit vector shape incorrect"

def test_analytic():
    #given
    rng = np.random.default_rng(5)
    A = np.diag(rng.uniform(1, 2, size=(10)))
    solver_r = functools.partial(fake_solver, A)
    trace_A_inv = np.trace(np.linalg.inv(A))
    C = rng.uniform(1, 2) * np.eye(10)
    solver_u = functools.partial(fake_solver, C)
    trace_C_inv = np.trace(np.linalg.inv(C))

    #when
    samples_r = rademacher_estimator(20, rng, n=10, solver=solver_r)
    samples_u = unitvec_estimator(20, rng, n=10, solver=solver_u)

    #expect
    assert np.allclose(samples_r, trace_A_inv), "Rademacher diag trace incorrect"
    assert np.allclose(samples_u, trace_C_inv), "Unit vector diag trace incorrect"

def test_probe():
    #given
    rng = np.random.default_rng(5)
    def solver(z): return z @ z

    #when
    samples_r = rademacher_estimator(10, rng, n=5, solver=solver)
    samples_u = unitvec_estimator(10, rng, n=5, solver=solver)

    #expect
    assert np.all(samples_r == 5), "Rademacher probing out of bounds"
    assert np.all(samples_u == 5), "Unit vector probing out of bounds"

def test_reproducibility():
    #given
    rng = np.random.default_rng(5)
    Q = np.linalg.qr(rng.normal(size=(10, 10)))[0]
    A = Q @ np.diag([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) @ Q.T #constructs a SPD matrix that's not diagonal or constant on the diagonal
    solver = functools.partial(fake_solver, A)

    #when
    samples_g1 = gaussian_estimator(20, np.random.default_rng(5), n=10, solver=solver)
    samples_g2 = gaussian_estimator(20, np.random.default_rng(5), n=10, solver=solver)
    samples_g3 = gaussian_estimator(20, np.random.default_rng(10), n=10, solver=solver)
    samples_r1 = rademacher_estimator(20, np.random.default_rng(5), n=10, solver=solver)
    samples_r2 = rademacher_estimator(20, np.random.default_rng(5), n=10, solver=solver)
    samples_r3 = rademacher_estimator(20, np.random.default_rng(10), n=10, solver=solver)
    samples_u1 = unitvec_estimator(20, np.random.default_rng(5), n=10, solver=solver)
    samples_u2 = unitvec_estimator(20, np.random.default_rng(5), n=10, solver=solver)
    samples_u3 = unitvec_estimator(20, np.random.default_rng(10), n=10, solver=solver)

    #expect
    assert np.array_equal(samples_g1, samples_g2) and not np.all(samples_g1 == samples_g3) and not np.all(samples_g2 == samples_g3), "Gaussian samples not reproducible"
    assert np.array_equal(samples_r1, samples_r2) and not np.all(samples_r1 == samples_r3) and not np.all(samples_r2 == samples_r3), "Rademacher samples not reproducible"
    assert np.array_equal(samples_u1, samples_u2) and not np.all(samples_u1 == samples_u3) and not np.all(samples_u2 == samples_u3), "Unit vector samples not reproducible"

def test_unbiased():
    #given
    rng = np.random.default_rng(5)
    Q = np.linalg.qr(rng.normal(size=(10, 10)))[0]
    A = Q @ np.diag([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) @ Q.T #constructs a SPD matrix that's not diagonal or constant on the diagonal
    A_inv = np.linalg.inv(A)
    trace_A_inv = np.trace(A_inv)
    def solver(z): return z.T @ A_inv @ z
    M = 10000

    #when
    samples_g = gaussian_estimator(M, rng, n=10, solver=solver)
    samples_r = rademacher_estimator(M, rng, n=10, solver=solver)
    samples_u = unitvec_estimator(M, rng, n=10, solver=solver)
    mean_g = np.mean(samples_g)
    mean_r = np.mean(samples_r)
    mean_u = np.mean(samples_u)
    std_err_g = np.std(samples_g, ddof=1) / np.sqrt(M)
    std_err_r = np.std(samples_r, ddof=1) / np.sqrt(M)
    std_err_u = np.std(samples_u, ddof=1) / np.sqrt(M)

    #expect
    assert np.abs(mean_g - trace_A_inv) < 4 * std_err_g, "Gaussian was biased"
    assert np.abs(mean_r - trace_A_inv) < 4 * std_err_r, "Rademacher was biased"
    assert np.abs(mean_u - trace_A_inv) < 4 * std_err_u, "Unit vector was biased"
    


