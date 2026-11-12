#test_harness
from harness import run, analyze
import numpy as np
import pytest
import functools

def test_analyze_perfect():
    #given
    fake_trace = 1
    fake_results_data = np.ones((50, 50))
    
    #when
    m = analyze(fake_results_data, fake_trace, 1e-6, 0.1)

    #expect
    assert m == 1

def test_analyze_hopeless():
    #given
    fake_trace = 1
    fake_results_data = np.zeros((50, 50))

    #when
    m = analyze(fake_results_data, fake_trace, 1e-6, 0.1)

    #expect
    assert m == -1

def test_analyze_known():
    #given
    fake_trace = 1
    fake_results_data1 = np.array([[3, 0, 0, 1]])
    fake_results_data2 = np.array([[3, 0, 0, 1],
                                   [3, 1, 0, 0],
                                   [3, 0, 1, 0]])

    #when
    m1 = analyze(fake_results_data1, fake_trace, 0.25, 0.1)
    m2 = analyze(fake_results_data2, fake_trace, 0.25, 0.5)

    #expect
    assert m1 == 3, f"One trial: m was expected to be 3, actually was {m1}"
    assert m2 == 4, f"Three trials: m was expected to be 4, actually was {m2}"

def test_analyze_delta_bounds():
    #given
    fake_trace = 1
    fake_results1 = np.array([[2, 0],
                              [2, 0],
                              [2, 0],
                              [2, 1],])
    fake_results2 = np.array([[2, 0],
                              [2, 0],
                              [2, 1],
                              [2, 1],])

    #when
    m1 = analyze(fake_results1, fake_trace, 0.25, 0.25)
    m2 = analyze(fake_results2, fake_trace, 0.25, 0.25)

    #expect
    assert m1 == 2, "at bounds"
    assert m2 == -1, "below bounds"

def test_analyze_epsilon_bounds():
    #given
    fake_trace = 1
    fake_results = np.array([[5, 0, 0, 0, 0]])

    #when
    m = analyze(fake_results, fake_trace, 0.25, 0.1)

    #expect
    assert m == 4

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