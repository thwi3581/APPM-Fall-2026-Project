import numpy as np
def gaussian_bound(epsilon, delta):
    return 20 / epsilon**2 * np.log(2 / delta)

def hutchinson_bound(epsilon, delta, n):
    return 6 / epsilon**2 * np.log(2 * n / delta) #rank is n for our matrices

def gaussian_bound_inverse(delta, M):
    return np.sqrt(20 * np.log(2 / delta) / M)

def hutchinson_bound_inverse(delta, M, n):
    return np.sqrt(6 * np.log(2 * n / delta) / M)
#def unit_vector_bound(epsilon, delta): not sure uses trace

def unitvec_bound(eps, delta, diag):
    diag = np.asarray(diag)
    r_D = diag.size * diag.max() / diag.sum()
    return 0.5 * eps**(-2) * np.log(2 / delta) * r_D**2