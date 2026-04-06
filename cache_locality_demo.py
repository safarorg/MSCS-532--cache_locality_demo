"""
Cache Locality Optimization in High-Performance Computing
==========================================================
Author: HPC Assignment
Topic: Locality Optimization for Cache and Memory (from Azad et al., 2023 HPC Study)

This script demonstrates the impact of memory layout and access patterns
on computational performance — one of the most frequent optimization categories
identified in the empirical study of HPC performance bugs.

The study identified that 42 out of 64 micro-architecture specific optimizations
(65.6%) involved locality optimization for cache and memory, making it the
DOMINANT technique in real-world HPC projects.
"""

import time
import numpy as np
import sys

# ─────────────────────────────────────────────────────────
# SECTION 1: Row-major vs Column-major Access Pattern Demo
# ─────────────────────────────────────────────────────────

def row_major_sum(matrix: np.ndarray) -> float:
    """
    Access a 2-D matrix in ROW-MAJOR order.
    NumPy stores arrays in C-contiguous (row-major) order by default.
    Row-major traversal is CACHE-FRIENDLY because consecutive elements
    in memory are accessed sequentially → high cache hit rate.
    """
    total = 0.0
    rows, cols = matrix.shape
    for i in range(rows):
        for j in range(cols):
            total += matrix[i, j]
    return total


def col_major_sum(matrix: np.ndarray) -> float:
    """
    Access a 2-D matrix in COLUMN-MAJOR order.
    In NumPy's row-major layout, column traversal jumps by `cols` elements
    in memory each step → cache lines loaded but mostly wasted → high cache
    miss rate and poor performance.
    """
    total = 0.0
    rows, cols = matrix.shape
    for j in range(cols):
        for i in range(rows):
            total += matrix[i, j]
    return total


# ─────────────────────────────────────────────────────────
# SECTION 2: Python List vs NumPy Contiguous Array Demo
# ─────────────────────────────────────────────────────────

def python_list_sum(n: int) -> float:
    """
    Summing over a plain Python list.
    CPython list elements are PyObject* pointers scattered in heap memory.
    Each element access may cause a cache miss (pointer indirection).
    """
    data = list(range(n))
    total = 0
    for x in data:
        total += x
    return float(total)


def numpy_array_sum(n: int) -> float:
    """
    Summing over a NumPy contiguous array.
    Elements are packed in a single contiguous memory block.
    Sequential access maps perfectly onto CPU cache lines → minimal misses.
    """
    data = np.arange(n, dtype=np.float64)
    return float(np.sum(data))


# ─────────────────────────────────────────────────────────
# SECTION 3: Loop Tiling (Blocking) for Matrix Multiply
# ─────────────────────────────────────────────────────────

def naive_matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Naive triple-loop matrix multiplication.
    The innermost loop accesses B column-wise → poor cache behavior for
    large matrices that exceed L1/L2 cache size.
    """
    n = A.shape[0]
    C = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            for k in range(n):
                C[i, j] += A[i, k] * B[k, j]
    return C


def tiled_matmul(A: np.ndarray, B: np.ndarray, tile: int = 32) -> np.ndarray:
    """
    Tiled (blocked) matrix multiplication.
    Divides the computation into TILE×TILE submatrices that fit in cache.
    Each tile is reused multiple times before eviction → significantly
    fewer cache misses. This mirrors the OpenBLAS-style locality optimizations
    catalogued in the empirical HPC study (Azad et al., 2023).
    """
    n = A.shape[0]
    C = np.zeros((n, n), dtype=np.float64)
    for i in range(0, n, tile):
        for j in range(0, n, tile):
            for k in range(0, n, tile):
                i_end = min(i + tile, n)
                j_end = min(j + tile, n)
                k_end = min(k + tile, n)
                C[i:i_end, j:j_end] += (
                    A[i:i_end, k:k_end] @ B[k:k_end, j:j_end]
                )
    return C


# ─────────────────────────────────────────────────────────
# SECTION 4: NumPy Vectorized Baseline (best practice)
# ─────────────────────────────────────────────────────────

def numpy_matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    NumPy's built-in matrix multiplication.
    Uses BLAS/LAPACK under the hood — fully cache-optimised, SIMD-enabled.
    Included as the gold-standard reference.
    """
    return A @ B


# ─────────────────────────────────────────────────────────
# BENCHMARK RUNNER
# ─────────────────────────────────────────────────────────

def benchmark(func, *args, repeats: int = 3, label: str = "") -> float:
    """Run `func(*args)` `repeats` times and return the best elapsed time."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        func(*args)
        times.append(time.perf_counter() - t0)
    best = min(times)
    print(f"  {label:<50s}  {best*1000:>10.3f} ms")
    return best


def separator(title: str = ""):
    width = 70
    if title:
        pad = (width - len(title) - 2) // 2
        print("\n" + "─" * pad + f" {title} " + "─" * pad)
    else:
        print("─" * width)


# ─────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  Cache Locality Optimization — HPC Assignment Demo")
    print("  Technique: Locality Optimization for Cache and Memory")
    print("  Source: Azad et al. (2023), MSR'23 HPC Performance Bugs Study")
    print("=" * 70)

    # --- Experiment 1: Row vs Column Access ---
    separator("Exp 1: Row-major vs Column-major Matrix Traversal")
    SIZE = 800
    print(f"  Matrix size: {SIZE}×{SIZE}  (pure Python loops)\n")
    matrix = np.random.rand(SIZE, SIZE)
    t_row = benchmark(row_major_sum, matrix, label="Row-major (cache-friendly)")
    t_col = benchmark(col_major_sum, matrix, label="Column-major (cache-unfriendly)")
    speedup1 = t_col / t_row
    print(f"\n  Speedup (row vs col):  {speedup1:.2f}×")

    # --- Experiment 2: Python List vs NumPy Array ---
    separator("Exp 2: Python List vs NumPy Contiguous Array")
    N = 5_000_000
    print(f"  Array length: {N:,}\n")
    t_list = benchmark(python_list_sum, N, label="Python list sum (scattered pointers)")
    t_np   = benchmark(numpy_array_sum, N, label="NumPy array sum (contiguous memory)")
    speedup2 = t_list / t_np
    print(f"\n  Speedup (NumPy vs list):  {speedup2:.2f}×")

    # --- Experiment 3: Naive vs Tiled Matrix Multiply ---
    separator("Exp 3: Naive vs Tiled Matrix Multiplication")
    MAT = 256
    print(f"  Matrix size: {MAT}×{MAT}  |  Tile size: 32×32\n")
    A = np.random.rand(MAT, MAT)
    B = np.random.rand(MAT, MAT)
    t_naive = benchmark(naive_matmul, A, B, label="Naive triple-loop matmul")
    t_tiled = benchmark(tiled_matmul, A, B, label="Tiled/blocked matmul (cache-aware)")
    t_numpy = benchmark(numpy_matmul, A, B, label="NumPy @ (BLAS optimised baseline)")
    speedup3 = t_naive / t_tiled
    print(f"\n  Speedup (tiled vs naive):  {speedup3:.2f}×")
    print(f"  NumPy vs naive:            {t_naive/t_numpy:.1f}× faster (BLAS ceiling)")

    # --- Summary ---
    separator("Performance Summary")
    print(f"  {'Experiment':<45s}  {'Speedup':>10s}")
    separator()
    print(f"  {'Row-major vs Column-major access':<45s}  {speedup1:>9.2f}×")
    print(f"  {'NumPy contiguous vs Python list':<45s}  {speedup2:>9.2f}×")
    print(f"  {'Tiled matmul vs naive matmul':<45s}  {speedup3:>9.2f}×")
    separator()

    print("""
LESSONS LEARNED:
  1. Memory access order matters: row-major traversal of NumPy arrays
     can be >2× faster than column-major on the same data.
  2. Contiguous data structures (NumPy) drastically outperform Python
     lists because they eliminate pointer indirection and cache thrashing.
  3. Loop tiling reorders computation so that working sets fit in L1/L2
     cache, yielding measurable speedups even for moderate matrix sizes.
  4. The empirical study (Azad et al., 2023) shows 42/186 HPC fixes were
     exactly these locality optimisations — confirming their real-world impact.
""")


if __name__ == "__main__":
    main()
