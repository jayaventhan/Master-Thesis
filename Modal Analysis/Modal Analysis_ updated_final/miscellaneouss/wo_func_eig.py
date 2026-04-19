import numpy as np
import sympy as sp

def wo_func_eig(A):
    _, N = A.shape
    char_eqn = np.poly(A)
    eigval = np.diag(np.roots(char_eqn))

    eigvi = np.zeros((N, N))

    for idx in range(N):
        si = eigval[idx]

        Atilde = (A - si * np.eye(N))
        Atilde_red = sp.Matrix(Atilde).rref()
        Atilde_red = np.array(Atilde_red)
        vi = [-Atilde_red[0:(N-1), N],1]
        vi = vi / np.linalg.norm(vi)
        eigvi[:, idx] = vi

    eigvec = eigvi
    return eigval, eigvec
