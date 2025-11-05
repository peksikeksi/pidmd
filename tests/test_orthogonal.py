"""
Test for orthogonal piDMD.

Simple validation test for the orthogonal Procrustes problem.
"""

import numpy as np
import sys

sys.path.insert(0, "..")

from pidmd import pidmd


def test_orthogonal():
    """Test orthogonal piDMD implementation."""

    np.random.seed(42)

    nx = 4  # Number of states
    nt = 1000  # Number of samples

    # Create a random orthogonal matrix
    A0 = np.random.randn(nx, nx)
    U, _, Vt = np.linalg.svd(A0)
    A_true = U @ Vt  # Make orthogonal

    # Generate data
    X = np.random.randn(nx, nt)
    Y = A_true @ X

    # Apply orthogonal piDMD
    pi_A, pi_vals = pidmd(X, Y, "orthogonal", nx)

    # Reconstruct full matrix
    I = np.eye(nx)
    A_reconstructed = pi_A(I)

    # Calculate error
    error = np.linalg.norm(A_true - A_reconstructed, "fro") / np.linalg.norm(
        A_true, "fro"
    )

    print("Orthogonal piDMD Test Results")
    print("=" * 40)
    print(f"Reconstruction error: {error:.8f}")
    print(f"Number of eigenvalues: {len(pi_vals)}")
    print(f"Eigenvalues (should be on unit circle):")
    print(f"  Magnitudes: {np.abs(pi_vals)}")

    # Verify error is small (should be nearly perfect with no noise)
    assert error < 1e-10, f"Orthogonal reconstruction error too large: {error}"

    # Verify all eigenvalues are on unit circle (orthogonal property)
    eig_mags = np.abs(pi_vals)
    assert np.allclose(eig_mags, 1.0, atol=1e-10), (
        f"Eigenvalues not on unit circle: {eig_mags}"
    )

    # Verify reconstructed matrix is orthogonal
    orthogonality_check = A_reconstructed.T @ A_reconstructed
    assert np.allclose(orthogonality_check, I, atol=1e-10), (
        "Reconstructed matrix is not orthogonal"
    )

    print("\n[PASS] All tests passed!")
    print("  - Reconstruction accurate")
    print("  - Eigenvalues on unit circle")
    print("  - Matrix is orthogonal")

    return error


if __name__ == "__main__":
    test_orthogonal()
