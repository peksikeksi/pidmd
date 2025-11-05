"""
Utility functions for piDMD.

Contains helper functions for linear algebra operations including
total least squares (TLS) and RQ decomposition.
"""

import numpy as np
from scipy import linalg


def tls(A, B):
    """
    Total Least Squares (TLS) solution.
    
    Solves the equation AX = B in the total least squares sense,
    accounting for noise in both A and B.
    
    Parameters
    ----------
    A : ndarray, shape (m, n)
        Coefficient matrix
    B : ndarray, shape (m, p)
        Right-hand side matrix
    
    Returns
    -------
    Xhat : ndarray, shape (n, p)
        TLS solution
    
    Notes
    -----
    Uses SVD decomposition to find the solution that minimizes
    the Frobenius norm of [A, B] perturbations.
    """
    n = A.shape[1]
    m = B.shape[1] if B.ndim > 1 else 1
    
    if A.shape[0] != B.shape[0]:
        raise ValueError('Matrices are not conformant.')
    
    # Ensure B is 2D
    if B.ndim == 1:
        B = B.reshape(-1, 1)
    
    R1 = np.hstack([A, B])
    _, _, V = np.linalg.svd(R1, full_matrices=False)
    
    r = A.shape[1]
    R_mat, _ = rq(V[:, r:])
    
    # Extract blocks
    Gamma = R_mat[n:, :]
    Z = R_mat[:n, :]
    
    # Solve using pseudo-inverse for robustness
    Xhat = -Z @ np.linalg.pinv(Gamma)
    
    return Xhat


def rq(A):
    """
    RQ decomposition.
    
    Performs RQ factorization of matrix A such that A = RQ,
    where R is upper triangular and Q is orthogonal.
    
    Parameters
    ----------
    A : ndarray, shape (m, n)
        Input matrix
    
    Returns
    -------
    R : ndarray
        Upper triangular matrix
    Q : ndarray
        Orthogonal matrix
    
    Notes
    -----
    RQ decomposition is the reverse of QR decomposition.
    Computed by flipping the matrix, applying QR, then flipping back.
    """
    n, m = A.shape
    
    # Flip and transpose
    Q, R = np.linalg.qr(np.flipud(A).T, mode='reduced')
    
    # Flip back
    R = np.rot90(R.T, 2)
    Q = np.flipud(Q.T)
    
    # Adjust dimensions if needed
    if n > m:
        R = np.hstack([np.zeros((n, n - m)), R])
        Q = np.vstack([np.zeros((n - m, m)), Q])
    
    return R, Q


def circulant_matrix(c):
    """
    Create a circulant matrix from a vector.
    
    Parameters
    ----------
    c : ndarray, shape (n,)
        First column/row of circulant matrix
    
    Returns
    -------
    C : ndarray, shape (n, n)
        Circulant matrix
    """
    from scipy.linalg import circulant
    return circulant(c)


def toeplitz_matrix(c, r=None):
    """
    Create a Toeplitz matrix.
    
    Parameters
    ----------
    c : ndarray
        First column
    r : ndarray, optional
        First row (if None, uses c)
    
    Returns
    -------
    T : ndarray
        Toeplitz matrix
    """
    from scipy.linalg import toeplitz
    return toeplitz(c, r)


def hankel_matrix(c, r=None):
    """
    Create a Hankel matrix.
    
    Parameters
    ----------
    c : ndarray
        First column
    r : ndarray, optional
        Last row (if None, uses zeros)
    
    Returns
    -------
    H : ndarray
        Hankel matrix
    """
    from scipy.linalg import hankel
    return hankel(c, r)

