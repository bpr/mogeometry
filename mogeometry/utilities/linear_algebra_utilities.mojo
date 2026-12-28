# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/numerical/
# linear_algebra_utilities.h and src/numerical/linear_algebra_utilities.cpp
# (commit 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and
# the geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Represents complex sparse systems and vectors in real form, for
molina's real solvers.

geometry-central solves some systems over the complex numbers (the
connection Laplacians, direction fields, the vector heat method). molina
is real, so here a complex `n x m` matrix is a real `2n x 2m` one, in the
layout of geometry-central's `complex_to_real`: an entry `a + ib` at
`(i, j)` is the block `[[a, -b], [b, a]]` at rows `2i, 2i + 1` and
columns `2j, 2j + 1`; and a complex vector of length `n` is the real
vector `(re0, im0, re1, im1, ...)` of length `2n`. A Hermitian matrix
becomes a symmetric one, so molina's solvers apply (`docs/plan.md`,
Complex operators).

`ComplexTriplets` collects a complex matrix's triplets and builds its
real form; `complex_to_real` and `real_to_complex` convert vectors;
`complexify` gives a real matrix's real form as a complex one (Eigen's
`cast<std::complex<double>>` followed by `complex_to_real`).
`CholeskyOrLU` factors a square system by Cholesky where it is definite
and by LU otherwise (geometry-central's `SquareSolver`, always LU, is
the fallback). Complex numbers are `Vector2`s (`x` real, `y` imaginary),
as in geometry-central.

*Differences from geometry-central:* there is no complex matrix type, so
there is no matrix `complex_to_real`; `ComplexTriplets.to_real` builds
the real form directly from the triplets, with the same entries (each
complex triplet becomes four real ones, summed in insertion order as
Eigen sums complex ones).

Examples:

```mojo
var triplets = ComplexTriplets()
triplets.add(0, 0, Vector2(1.0, 2.0))  # 1 + 2i at (0, 0)
var a = triplets.to_real(1, 1)  # [[1, -2], [2, 1]]
var x = complex_to_real([Vector2(3.0, 4.0)])  # (3, 4)
```
"""

from std.os import abort

from molina import CSRMatrix, RealArray, SparseCholesky, SparseLU, real_vector

from mogeometry.errors import GeometryError
from mogeometry.utilities.vector2 import Vector2


struct ComplexTriplets(Copyable, Movable, Sized):
    """Collects the triplets of a complex sparse matrix, to build in real
    form (geometry-central's
    `std::vector<Eigen::Triplet<std::complex<double>>>` with
    `set_from_triplets`)."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var rows: List[Int]
    """The row of each triplet (complex index)."""
    var cols: List[Int]
    """The column of each triplet (complex index)."""
    var values: List[Vector2]
    """The value of each triplet."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, capacity: Int = 0):
        """Creates an empty list of triplets.

        Args:
            capacity: How many triplets to reserve room for.
        """
        self.rows = List[Int](capacity=capacity)
        self.cols = List[Int](capacity=capacity)
        self.values = List[Vector2](capacity=capacity)

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def __len__(self) -> Int:
        """Returns the number of triplets.

        Returns:
            How many were added.
        """
        return len(self.rows)

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def add(mut self, i: Int, j: Int, z: Vector2):
        """Adds `z` at `(i, j)`; duplicates are summed.

        Args:
            i: The row.
            j: The column.
            z: The value.
        """
        self.rows.append(i)
        self.cols.append(j)
        self.values.append(z)

    def add(mut self, i: Int, j: Int, x: Float64):
        """Adds the real number `x` at `(i, j)`.

        Args:
            i: The row.
            j: The column.
            x: The value.
        """
        self.add(i, j, Vector2(x, 0.0))

    def to_real(self, nrows: Int, ncols: Int) raises GeometryError -> CSRMatrix:
        """Returns the real form of the complex `nrows x ncols` matrix: four
        real entries for each complex one, explicit zeros included (as
        `complex_to_real` stores them).

        Args:
            nrows: The complex matrix's rows.
            ncols: The complex matrix's columns.

        Returns:
            The `2 nrows x 2 ncols` real matrix.

        Raises:
            GeometryError: If an index is out of range.
        """
        var m = 4 * len(self)
        var rows = List[Int](capacity=m)
        var cols = List[Int](capacity=m)
        var vals = List[Float64](capacity=m)
        for k in range(len(self)):
            var i = 2 * self.rows[k]
            var j = 2 * self.cols[k]
            var z = self.values[k]
            rows.append(i)
            cols.append(j)
            vals.append(z.x)
            rows.append(i)
            cols.append(j + 1)
            vals.append(-z.y)
            rows.append(i + 1)
            cols.append(j)
            vals.append(z.y)
            rows.append(i + 1)
            cols.append(j + 1)
            vals.append(z.x)
        return CSRMatrix.from_coo(2 * nrows, 2 * ncols, rows, cols, vals)


def complex_to_real(z: List[Vector2]) raises GeometryError -> RealArray:
    """Returns a complex vector in real form (geometry-central's
    `complex_to_real`).

    Args:
        z: The complex vector.

    Returns:
        `(z[0].x, z[0].y, z[1].x, ...)`, of length `2 len(z)`.

    Raises:
        GeometryError: If molina cannot allocate the vector.
    """
    var out = real_vector(2 * len(z))
    for i in range(len(z)):
        # SAFETY: `i < len(z)`, and `out` has `2 * len(z)` entries.
        out.unsafe_set(2 * i, z[i].x)
        out.unsafe_set(2 * i + 1, z[i].y)
    return out^


def real_to_complex(v: RealArray) -> List[Vector2]:
    """Returns a real-form vector as a complex one (geometry-central's
    `real_to_complex`).

    Args:
        v: The real vector, of even length.

    Returns:
        The complex vector, `Vector2(v[2i], v[2i + 1])` at `i`.
    """
    var n = len(v) // 2
    var out = List[Vector2](capacity=n)
    for i in range(n):
        # SAFETY: `i < len(v) // 2`, so `2 * i + 1 < len(v)`.
        out.append(Vector2(v.unsafe_get(2 * i), v.unsafe_get(2 * i + 1)))
    return out^


def complexify(A: CSRMatrix) raises GeometryError -> CSRMatrix:
    """Returns a real matrix as a complex one, in real form: each entry `a` at
    `(i, j)` becomes `a` at `(2i, 2j)` and `(2i + 1, 2j + 1)` (no explicit
    zeros for the imaginary parts).

    Args:
        A: The real matrix.

    Returns:
        The `2 nrows x 2 ncols` real form.

    Raises:
        GeometryError: If molina's `CSRMatrix.from_coo` does.
    """
    var m = 2 * len(A.data)
    var rows = List[Int](capacity=m)
    var cols = List[Int](capacity=m)
    var vals = List[Float64](capacity=m)
    for i in range(A.nrows):
        for t in range(A.indptr[i], A.indptr[i + 1]):
            var j = A.indices[t]
            for p in range(2):
                rows.append(2 * i + p)
                cols.append(2 * j + p)
                vals.append(A.data[t])
    return CSRMatrix.from_coo(2 * A.nrows, 2 * A.ncols, rows, cols, vals)


def _csr_from_row_runs(
    n_rows: Int,
    n_cols: Int,
    row_start: List[Int],
    cols: List[Int],
    vals: List[Float64],
) raises GeometryError -> CSRMatrix:
    """Builds a matrix from entries grouped by row: row `i`'s are at
    `row_start[i]:row_start[i + 1]` of `cols` and `vals`. A row's entries
    in one column are summed in their order and its columns sorted, so the
    result is, bit for bit, `CSRMatrix.from_coo` of the same triplets in
    the same order; but the caller groups the rows (a builder that knows
    its rows' sizes can, for less than a sort of the triplets)."""
    var nnz = row_start[n_rows]
    var slot = List[Int](length=n_cols, fill=-1)
    var indptr = List[Int](length=n_rows + 1, fill=0)
    var indices = List[Int](length=nnz, fill=0)
    var data = List[Float64](length=nnz, fill=0.0)
    # SAFETY: the caller's `row_start` ascends from 0 to `nnz` in `n_rows + 1`
    # entries, and `cols` and `vals` have `nnz`, so `k` is below `nnz`. `j` is
    # checked to be below `n_cols`, the length of `slot`. `top` counts entries
    # met so far, so it is below `nnz`, the length of `indices` and `data`, when
    # written at; `at`, `a`, and `b` are below `top`, and `b` stops at `first`.
    var rs = row_start.unsafe_ptr()
    var cp = cols.unsafe_ptr()
    var vp = vals.unsafe_ptr()
    var sp = slot.unsafe_ptr()
    var ip = indices.unsafe_ptr()
    var dp = data.unsafe_ptr()
    var top = 0
    for i in range(n_rows):
        var first = top
        for k in range(rs.unsafe_offset(i)[], rs.unsafe_offset(i + 1)[]):
            var j = cp.unsafe_offset(k)[]
            if j < 0 or j >= n_cols:
                raise GeometryError(
                    .index, "_csr_from_row_runs: column index out of range"
                )
            var at = sp.unsafe_offset(j)[]
            if at >= first:
                dp.unsafe_offset(at)[] += vp.unsafe_offset(k)[]
            else:
                sp.unsafe_offset(j)[] = top
                ip.unsafe_offset(top)[] = j
                dp.unsafe_offset(top)[] = vp.unsafe_offset(k)[]
                top += 1
        # insertion sort of the row's distinct columns: rows are short
        for a in range(first + 1, top):
            var j = ip.unsafe_offset(a)[]
            var x = dp.unsafe_offset(a)[]
            var b = a - 1
            while b >= first and ip.unsafe_offset(b)[] > j:
                ip.unsafe_offset(b + 1)[] = ip.unsafe_offset(b)[]
                dp.unsafe_offset(b + 1)[] = dp.unsafe_offset(b)[]
                b -= 1
            ip.unsafe_offset(b + 1)[] = j
            dp.unsafe_offset(b + 1)[] = x
        indptr[i + 1] = top
    indices.resize(top, 0)
    data.resize(top, 0.0)
    return CSRMatrix(n_rows, n_cols, indptr^, indices^, data^)


struct CholeskyOrLU(Movable):
    """Factors a square sparse matrix: by molina's `SparseCholesky` if the
    matrix is symmetric positive definite and Cholesky was asked for, else
    by its `SparseLU`."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _cholesky: Optional[SparseCholesky]
    """The Cholesky factorization, if Cholesky succeeded."""
    var _lu: Optional[SparseLU]
    """The LU factorization, if Cholesky was not tried or failed."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(
        out self, A: CSRMatrix, *, try_cholesky: Bool
    ) raises GeometryError:
        """Factors `A`: by Cholesky if `try_cholesky` and that succeeds
        (it fails on a matrix that is not numerically definite), else by
        LU.

        Args:
            A: The square matrix (symmetric if `try_cholesky`; Cholesky
                reads one triangle).
            try_cholesky: Whether to try Cholesky first.

        Raises:
            GeometryError: If LU fails: `A` is not square, or is singular.
        """
        if try_cholesky:
            try:
                self._cholesky = SparseCholesky(A)
                self._lu = None
                return
            except:
                pass
        self._cholesky = None
        self._lu = SparseLU(A)

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def is_cholesky(self) -> Bool:
        """Returns whether the matrix was factored by Cholesky.

        Returns:
            True for Cholesky, False for LU.
        """
        return Bool(self._cholesky)

    def solve(self, b: RealArray) raises GeometryError -> RealArray:
        """Returns the solution of `A x = b`.

        Args:
            b: The right-hand side.

        Returns:
            `x`.

        Raises:
            GeometryError: If `b` has the wrong length.
        """
        if case .some(ref cholesky) = self._cholesky:
            return cholesky.solve(b)
        guard case .some(ref lu) = self._lu else:
            abort("CholeskyOrLU: the constructor sets one factorization")
        return lu.solve(b)
