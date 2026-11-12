#test_harness.py
from harness import run
import numpy as np
import pytest
import functools

def test_run_shape():
    #given
    ss = np.random.SeedSequence(5)
    def fake_estimator(M, rng):
        return np.ones((M))

    #when
    result = run(20, 40, fake_estimator, ss)

    #expect
    assert result.shape == (20, 40)

def test_run_known():
    #given
    ss = np.random.SeedSequence(5)
    def fake_estimator(M, rng):
        return np.arange(0, M)

    #when
    result = run(20, 40, fake_estimator, ss)

    #expect
    assert np.all(result == np.arange(0, 40))

def test_run_differs():
    #given
    ss = np.random.SeedSequence(5)
    def fake_estimator(M, rng):
        return rng.random(M)

    #when
    results = run(20, 40, fake_estimator, ss)

    #expect
    assert len(np.unique(results, axis=0)) == len(results) #drops any non-unique rows

def test_run_reproducible():
    #given
    ss1 = np.random.SeedSequence(5)
    ss2 = np.random.SeedSequence(5)
    def fake_estimator(M, rng):
        return rng.random(M)

    #when
    results1 = run(20, 40, fake_estimator, ss1)
    results2 = run(20, 40, fake_estimator, ss2)

    #expect
    assert np.array_equal(results1, results2)