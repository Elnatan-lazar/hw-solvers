"""
Performance comparison between scipy.optimize.root and numpy.linalg.solve
for solving linear systems Ax = b.
"""

import os
# Pin BLAS to a single thread (must be set before importing numpy).
# Multi-threaded BLAS adds thread-scheduling noise that distorts the timings
# of small and medium systems; one thread gives a fair, stable comparison.
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import time
import numpy as np
from scipy.optimize import root
import matplotlib.pyplot as plt


# ── Part A ────────────────────────────────────────────────────────────────────

def solve_with_root(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Solve the linear system Ax = b using scipy.optimize.root.

    Parameters
    ----------
    a : np.ndarray
        Square coefficient matrix of shape (N, N).
    b : np.ndarray
        Right-hand side vector of shape (N,).

    Returns
    -------
    np.ndarray
        Solution vector x such that Ax ≈ b.

    Examples
    --------
    >>> import numpy as np
    >>> a = np.array([[2.0, 1.0], [1.0, 3.0]])
    >>> b = np.array([5.0, 10.0])
    >>> x = solve_with_root(a, b)
    >>> np.allclose(a @ x, b)
    True
    >>> a2 = np.array([[1.0]])
    >>> b2 = np.array([7.0])
    >>> np.allclose(solve_with_root(a2, b2), [7.0])
    True
    """
    def f(x):
        return a @ x - b

    # The Jacobian of f(x) = a @ x - b is the constant matrix a.
    # Supplying it saves scipy from estimating it by finite differences.
    result = root(f, x0=np.zeros_like(b, dtype=float), jac=lambda x: a)
    return result.x


# ── Part B ────────────────────────────────────────────────────────────────────

def validate(n_trials: int = 20, max_n: int = 50) -> None:
    """
    Validate solve_with_root against numpy.linalg.solve on random inputs.

    Generates random well-conditioned systems and checks that both methods
    produce the same solution within floating-point tolerance.
    """
    rng = np.random.default_rng(42)
    all_passed = True
    for _ in range(n_trials):
        n = rng.integers(1, max_n + 1)
        a = rng.standard_normal((n, n))
        # Make diagonally dominant to ensure the system is well-conditioned
        a += n * np.eye(n)
        b = rng.standard_normal(n)

        x_root = solve_with_root(a, b)
        x_np = np.linalg.solve(a, b)

        if not np.allclose(x_root, x_np, atol=1e-6):
            print(f"MISMATCH for n={n}: max diff = {np.max(np.abs(x_root - x_np)):.2e}")
            all_passed = False

    if all_passed:
        print(f"Validation passed: all {n_trials} random trials matched numpy.linalg.solve.")


# ── Part C ────────────────────────────────────────────────────────────────────

def benchmark(sizes: list[int], n_repeats: int = 5) -> tuple[list[float], list[float]]:
    """
    Measure average runtime of both solvers over a range of matrix sizes.

    Parameters
    ----------
    sizes     : list of integer matrix sizes N to test.
    n_repeats : number of timed runs per size (results are averaged).

    Returns
    -------
    (times_root, times_numpy) : two lists of average runtimes in seconds.
    """
    rng = np.random.default_rng(0)
    times_root, times_numpy = [], []

    for n in sizes:
        a = rng.standard_normal((n, n)) + n * np.eye(n)
        b = rng.standard_normal(n)

        # --- scipy.optimize.root ---
        t0 = time.perf_counter()
        for _ in range(n_repeats):
            solve_with_root(a, b)
        times_root.append((time.perf_counter() - t0) / n_repeats)

        # --- numpy.linalg.solve ---
        t0 = time.perf_counter()
        for _ in range(n_repeats):
            np.linalg.solve(a, b)
        times_numpy.append((time.perf_counter() - t0) / n_repeats)

    return times_root, times_numpy


def plot_comparison(sizes: list[int],
                    times_root: list[float],
                    times_numpy: list[float],
                    output_path: str = "comparison.png") -> None:
    """Save a performance-comparison plot to *output_path*."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(sizes, times_root,  label="scipy.optimize.root", color="steelblue", linewidth=1.8)
    ax.plot(sizes, times_numpy, label="numpy.linalg.solve",  color="tomato",    linewidth=1.8)
    ax.set_xlabel("Matrix size N")
    ax.set_ylabel("Average runtime (s, log scale)")
    ax.set_yscale("log")
    ax.set_title("Linear solver performance: scipy.optimize.root vs numpy.linalg.solve")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    print(f"Plot saved to {output_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import doctest
    doctest.testmod(verbose=False)

    print("-- Validation --")
    validate()

    print("\n-- Benchmarking (this may take a minute) --")
    # Use a non-uniform spacing: dense at small N, sparser at large N
    sizes = list(range(1, 20)) + list(range(20, 100, 5)) + list(range(100, 1001, 50))
    times_root, times_numpy = benchmark(sizes)

    plot_comparison(sizes, times_root, times_numpy)
