"""
Core piDMD implementation.

This module contains the main pidmd function that computes physics-informed
dynamic mode decompositions for various matrix manifolds.
"""

import numpy as np
from scipy import linalg
from scipy.sparse import spdiags, diags
from scipy.sparse.linalg import eigs as sparse_eigs
from .utils import tls, rq


def pidmd(X, Y, method, *args):
    """
    Physics-informed dynamic mode decomposition.
    
    Computes a dynamic mode decomposition when the solution matrix is
    constrained to lie in a matrix manifold.
    
    Parameters
    ----------
    X : ndarray, shape (nx, nt)
        Data matrix at time t
    Y : ndarray, shape (nx, nt)
        Data matrix at time t+1
    method : str
        Matrix manifold constraint. Options:
        - 'exact', 'exactSVDS': Low-rank (classical DMD)
        - 'orthogonal': Orthogonal/unitary matrices (energy-preserving)
        - 'symmetric', 'skewsymmetric': Symmetric/skew-symmetric matrices
        - 'diagonal', 'diagonalpinv', 'diagonaltls': Diagonal/banded matrices
        - 'symtridiagonal': Symmetric tridiagonal matrices
        - 'uppertriangular', 'lowertriangular': Triangular matrices
        - 'circulant', 'circulantTLS', 'circulantunitary', 'circulantsymmetric',
          'circulantskewsymmetric': Circulant matrices (1D periodic)
        - 'BCCB', 'BCCBtls', 'BCCBunitary', 'BCCBsymmetric', 
          'BCCBskewsymmetric': Block-circulant matrices (2D periodic)
        - 'toeplitz', 'hankel': Toeplitz/Hankel matrices
    *args : optional
        Additional method-specific arguments (e.g., rank, bandwidth)
    
    Returns
    -------
    A : callable or ndarray
        Linear operator (either as function or matrix)
    eVals : ndarray, optional
        Eigenvalues (if requested)
    eVecs : ndarray, optional
        Eigenvectors (if requested)
    
    Examples
    --------
    >>> X = np.random.randn(10, 100)
    >>> Y = np.random.randn(10, 100)
    >>> A, evals = pidmd(X, Y, 'orthogonal')
    """
    
    nx, nt = X.shape
    
    # ========== EXACT DMD ==========
    if method in ['exact', 'exactSVDS']:
        r = args[0] if len(args) > 0 else min(nx, nt)
        
        if method == 'exact':
            Ux, Sx, Vx = np.linalg.svd(X, full_matrices=False)
            Ux = Ux[:, :r]
            Sx = np.diag(Sx[:r])
            Vx = Vx[:r, :].T
        else:  # exactSVDS
            from scipy.sparse.linalg import svds
            Ux, Sx, Vx = svds(X, k=r)
            Sx = np.diag(Sx)
        
        Atilde = Ux.T @ Y @ Vx @ np.linalg.pinv(Sx)
        A = lambda v: Ux @ (Atilde @ (Ux.T @ v))
        
        eVals = np.linalg.eigvals(Atilde)
        eVecs = None
        if len(args) > 1 and args[1] == 'eigs':
            eVecs_tilde, eVals = np.linalg.eig(Atilde)
            eVecs = Y @ Vx @ np.linalg.pinv(Sx) @ eVecs_tilde / eVals
        
        return (A, eVals, eVecs) if eVecs is not None else (A, eVals)
    
    # ========== ORTHOGONAL DMD ==========
    elif method == 'orthogonal':
        r = args[0] if len(args) > 0 else min(nx, nt)
        
        Ux, _, _ = np.linalg.svd(X, full_matrices=False)
        Ux = Ux[:, :r]
        Yproj = Ux.T @ Y
        Xproj = Ux.T @ X
        
        Uyx, _, Vyx = np.linalg.svd(Yproj @ Xproj.T, full_matrices=False)
        Aproj = Uyx @ Vyx
        
        A = lambda v: Ux @ (Aproj @ (Ux.T @ v))
        
        eVals = np.linalg.eigvals(Aproj)
        eVecs = None
        if len(args) > 1 and args[1] == 'eigs':
            eVecs_proj, eVals = np.linalg.eig(Aproj)
            eVecs = Ux @ eVecs_proj
        
        return (A, eVals, eVecs, Aproj) if eVecs is not None else (A, eVals)
    
    # ========== TRIANGULAR MATRICES ==========
    elif method == 'uppertriangular':
        R, Q = rq(X)
        Ut = np.triu(Y @ Q.T)
        A = Ut @ np.linalg.inv(R)
        return A
    
    elif method == 'lowertriangular':
        X_flip = np.flipud(X)
        Y_flip = np.flipud(Y)
        A_upper = pidmd(X_flip, Y_flip, 'uppertriangular')
        A = np.rot90(A_upper, 2)
        return A
    
    # ========== DIAGONAL/BANDED MATRICES ==========
    elif method.startswith('diagonal') or method == 'symtridiagonal':
        
        if method.startswith('diagonal'):
            # Parse bandwidth argument
            if len(args) > 0:
                d = args[0]
                if np.isscalar(d):
                    d = d * np.ones((nx, 2))
                elif len(d) == nx:
                    d = np.tile(d, (2, 1)).T
                elif d.shape != (nx, 2):
                    raise ValueError('Diagonal bandwidth is not in allowable format.')
            else:
                d = np.ones((nx, 2))
            
            # Build sparse diagonal matrix
            I_list, J_list, R_list = [], [], []
            
            for j in range(nx):
                l1 = max(j - int(d[j, 0]) + 1, 0)
                l2 = min(j + int(d[j, 1]), nx)
                C = X[l1:l2, :]
                b = Y[j, :]
                
                if method == 'diagonal':
                    sol = b @ np.linalg.pinv(C)
                elif method == 'diagonalpinv':
                    sol = b @ np.linalg.pinv(C)
                elif method == 'diagonaltls':
                    sol = tls(C.T, b.T).T
                
                I_list.extend([j] * (l2 - l1))
                J_list.extend(range(l1, l2))
                R_list.extend(sol.flatten())
            
            from scipy.sparse import csr_matrix
            A_sparse = csr_matrix((R_list, (I_list, J_list)), shape=(nx, nx))
            A = lambda v: A_sparse @ v
            
            # Eigenvalues
            eVals = sparse_eigs(A_sparse, k=min(nx-2, 10), return_eigenvectors=False)
            return (A, eVals)
        
        elif method == 'symtridiagonal':
            T1e = np.linalg.norm(X, axis=1)**2
            T1 = np.diag(T1e)
            T2e = np.sum(X[1:, :] * X[:-1, :], axis=1)
            T2 = np.diag(T2e, -1)[:nx, :nx-1]
            T3e = np.concatenate([[0], np.sum(X[2:, :] * X[:-2, :], axis=1)])
            T3 = np.diag(T1e[:-1] + T1e[1:]) + np.diag(T3e[1:], 1) + np.diag(T3e[1:], -1)
            T = np.block([[T1, T2], [T2.T, T3]])
            
            d_vec = np.concatenate([
                np.sum(X * Y, axis=1),
                np.sum(X[:-1, :] * Y[1:, :], axis=1) + np.sum(X[1:, :] * Y[:-1, :], axis=1)
            ])
            c = np.linalg.solve(np.real(T), np.real(d_vec))
            
            A = np.diag(c[:nx]) + np.diag(np.concatenate([[0], c[nx:]]), 1) + \
                np.diag(np.concatenate([c[nx:], [0]]), -1)
            return A
    
    # ========== SYMMETRIC/SKEW-SYMMETRIC ==========
    elif method in ['symmetric', 'skewsymmetric']:
        Ux, S, V = np.linalg.svd(X, full_matrices=False)
        C = Ux.T @ Y @ V.T
        C1 = C.copy()
        
        r = args[0] if len(args) > 0 else np.linalg.matrix_rank(X)
        Ux = Ux[:, :r]
        S = np.diag(S[:r])
        Yf = np.zeros((r, r), dtype=complex)
        
        if method == 'symmetric':
            for i in range(r):
                Yf[i, i] = np.real(C1[i, i]) / S[i, i]
                for j in range(i + 1, r):
                    Yf[i, j] = (S[i, i] * np.conj(C1[j, i]) + S[j, j] * C1[i, j]) / \
                               (S[i, i]**2 + S[j, j]**2)
            Yf = Yf + Yf.T - np.diag(np.diag(np.real(Yf)))
        
        elif method == 'skewsymmetric':
            for i in range(r):
                Yf[i, i] = 1j * np.imag(C1[i, i]) / S[i, i]
                for j in range(i + 1, r):
                    Yf[i, j] = (-S[i, i] * np.conj(C1[j, i]) + S[j, j] * C1[i, j]) / \
                               (S[i, i]**2 + S[j, j]**2)
            Yf = Yf - Yf.T - 1j * np.diag(np.diag(np.imag(Yf)))
        
        A = lambda v: Ux @ Yf @ (Ux.T @ v)
        eVals = np.linalg.eigvals(Yf)
        eVecs = None
        if len(args) > 1 and args[1] == 'eigs':
            eVecs_f, eVals = np.linalg.eig(Yf)
            eVecs = Ux @ eVecs_f
        
        return (A, eVals, eVecs) if eVecs is not None else (A, eVals)
    
    # ========== TOEPLITZ/HANKEL ==========
    elif method in ['toeplitz', 'hankel']:
        J = np.eye(nx) if method == 'toeplitz' else np.fliplr(np.eye(nx))
        
        Am = np.fft.fft(np.vstack([np.eye(nx), np.zeros((nx, nx))]), axis=0).T / np.sqrt(2 * nx)
        B = np.fft.fft(np.vstack([(J @ X).T, np.zeros((nt, nx))]), axis=0).T / np.sqrt(2 * nx)
        BtB = B.conj().T @ B
        
        AAt_fft = np.fft.ifft(np.fft.fft(np.vstack([np.eye(nx), np.zeros((nx, nx)), 
                                                      np.zeros((nx, 2*nx))])).T).T
        y = np.diag(Am.conj().T @ np.conj(Y) @ B)
        L = (AAt_fft * BtB.T).T
        
        d = np.concatenate([np.linalg.solve(L[:-1, :-1], y[:-1]), [0]])
        newA = np.fft.ifft(np.fft.fft(np.diag(d)).T).T
        A = newA[:nx, :nx] @ J
        
        return A
    
    # ========== CIRCULANT MATRICES ==========
    elif method.startswith('circulant'):
        fX = np.fft.fft(X, axis=0)
        fY = np.fft.fft(Y, axis=0)
        
        d = np.zeros(nx, dtype=complex)
        
        if method.endswith('TLS'):
            for j in range(nx):
                d[j] = tls(fX[j, :].reshape(-1, 1), fY[j, :].reshape(-1, 1)).item()
        else:
            d = np.diag(fX @ fY.conj().T) / np.linalg.norm(fX, axis=1)**2
            
            if method.endswith('unitary'):
                d = np.exp(1j * np.angle(d))
            elif method.endswith('symmetric'):
                d = np.real(d)
            elif method.endswith('skewsymmetric'):
                d = 1j * np.imag(d)
        
        eVals = d.copy()
        eVecs = np.fft.fft(np.eye(nx), axis=0)
        
        # Rank constraint
        if len(args) > 0:
            r = args[0]
            res = np.abs(np.diag(fX @ fY.conj().T)) / np.linalg.norm(fX.T, axis=0)
            idx = np.argsort(res)[:nx - r]
            d[idx] = 0
            eVals = np.delete(eVals, idx)
            eVecs = np.delete(eVecs, idx, axis=1)
        
        A = lambda v: np.fft.ifft(d.reshape(-1, 1) * np.fft.fft(v, axis=0), axis=0).real if np.all(np.imag(d) == 0) else np.fft.ifft(d.reshape(-1, 1) * np.fft.fft(v, axis=0), axis=0)
        
        return (A, eVals, eVecs)
    
    # ========== BCCB MATRICES ==========
    elif method.startswith('BCCB'):
        if len(args) == 0:
            raise ValueError('Need to specify size of blocks for BCCB method.')
        
        s = args[0]
        p = np.prod(s)
        
        # Block DFT
        aF = lambda x: np.fft.fft2(x.reshape(s[0], s[1], -1), 
                                     axes=(0, 1)).reshape(p, -1) / np.sqrt(p)
        aFt = lambda x: np.conj(aF(np.conj(x)))
        
        fX = aF(np.conj(X))
        fY = aF(np.conj(Y))
        d = np.zeros(p, dtype=complex)
        
        for j in range(p):
            if method == 'BCCB':
                d[j] = np.conj(fX[j, :] @ fY[j, :].conj()) / np.linalg.norm(fX[j, :])**2
            elif method == 'BCCBtls':
                d[j] = tls(fX[j, :].reshape(-1, 1), fY[j, :].reshape(-1, 1)).item()
            elif method == 'BCCBskewsymmetric':
                d[j] = 1j * np.imag(fY[j, :] @ np.linalg.pinv(fX[j, :].reshape(1, -1)))
            elif method == 'BCCBsymmetric':
                d[j] = np.real(fY[j, :] @ np.linalg.pinv(fX[j, :].reshape(1, -1)))
            elif method == 'BCCBunitary':
                d[j] = np.exp(1j * np.angle(fY[j, :] @ np.linalg.pinv(fX[j, :].reshape(1, -1))))
        
        # Rank constraint
        if len(args) > 1:
            r = args[1]
            res = np.abs(np.diag(fX @ fY.conj().T)) / np.linalg.norm(fX.T, axis=0)
            idx = np.argsort(res)[:nx - r]
            d[idx] = 0
        
        A = lambda x: aF(np.conj(d).reshape(-1, 1) * aFt(x))
        
        return (A, d)
    
    else:
        raise ValueError(f"Method '{method}' is not implemented.")

