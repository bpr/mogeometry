# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/numerical/
# linear_algebra_utilities.h and src/numerical/linear_algebra_utilities.cpp
# (commit 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and
# the geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""
Complex systems in real form (`mogeometry.utilities.linear_algebra_utilities`)
==============================================================================
geometry-central solves some systems over the complex numbers (the
connection Laplacians, direction fields, the vector heat method). molina
is real, so here a complex `n x m` matrix is a real `2n x 2m` one, in the
layout of geometry-central's `complexToReal`: an entry `a + ib` at
`(i, j)` is the block `[[a, -b], [b, a]]` at rows `2i, 2i + 1` and
columns `2j, 2j + 1`; and a complex vector of length `n` is the real
vector `(re0, im0, re1, im1, ...)` of length `2n`. A Hermitian matrix
becomes a symmetric one, so molina's solvers apply (`docs/plan.md`,
Complex operators).

`ComplexTriplets` collects a complex matrix's triplets and builds its
real form; `complex_to_real` and `real_to_complex` convert vectors.
Complex numbers are `Vector2`s (`x` real, `y` imaginary), as in
geometry-central.

Differences from geometry-central: no complex matrix type, so there is
no matrix `complexToReal`; `ComplexTriplets.to_real` builds the real
form directly from the triplets, with the same entries (each complex
triplet becomes four real ones, summed in insertion order as Eigen sums
complex ones).
"""

from molina import CSRMatrix, RealArray, real_vector

from mogeometry.utilities.vector2 import Vector2


struct ComplexTriplets(Copyable, Movable, Sized):
    """The triplets of a complex sparse matrix, to build in real form
    (geometry-central's `std::vector<Eigen::Triplet<std::complex<double>>>`
    with `setFromTriplets`)."""

    var rows: List[Int]
    """The row of each triplet (complex index)."""
    var cols: List[Int]
    """The column of each triplet (complex index)."""
    var values: List[Vector2]
    """The value of each triplet."""

    def __init__(out self, capacity: Int = 0):
        """No triplets.

        Args:
            capacity: How many triplets to reserve room for.
        """
        self.rows = List[Int](capacity=capacity)
        self.cols = List[Int](capacity=capacity)
        self.values = List[Vector2](capacity=capacity)

    def __len__(self) -> Int:
        """The number of triplets.

        Returns:
            How many were added.
        """
        return len(self.rows)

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

    def to_real(self, nrows: Int, ncols: Int) raises -> CSRMatrix:
        """The real form of the complex `nrows x ncols` matrix: four real
        entries for each complex one, explicit zeros included (as
        `complexToReal` stores them).

        Args:
            nrows: The complex matrix's rows.
            ncols: The complex matrix's columns.

        Returns:
            The `2 nrows x 2 ncols` real matrix.

        Raises:
            If an index is out of range.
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


def complex_to_real(z: List[Vector2]) raises -> RealArray:
    """A complex vector in real form (geometry-central's `complexToReal`).

    Args:
        z: The complex vector.

    Returns:
        `(z[0].x, z[0].y, z[1].x, ...)`, of length `2 len(z)`.

    Raises:
        If molina cannot allocate the vector.
    """
    var out = real_vector(2 * len(z))
    for i in range(len(z)):
        out.unsafe_set(2 * i, z[i].x)
        out.unsafe_set(2 * i + 1, z[i].y)
    return out^


def real_to_complex(v: RealArray) -> List[Vector2]:
    """A real-form vector as a complex one (geometry-central's
    `realToComplex`).

    Args:
        v: The real vector, of even length.

    Returns:
        The complex vector, `Vector2(v[2i], v[2i + 1])` at `i`.
    """
    var n = len(v) // 2
    var out = List[Vector2](capacity=n)
    for i in range(n):
        out.append(Vector2(v.unsafe_get(2 * i), v.unsafe_get(2 * i + 1)))
    return out^
