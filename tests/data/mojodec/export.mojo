"""Writes MojoDEC's DEC operators on the geometry meshes, as reference data
for tests/test_geometry.mojo.

MojoDEC (a sibling checkout at ../MojoDEC) builds a `SimplicialComplex`
from each triangle mesh of tests/data/geometry/reference.txt (the ones
without mutations) and writes its circumcentric Hodge stars, its edges
and faces with their orientations, `d0`, `d1`, and its Laplacian
`d0^T star1 d0`. mogeometry does not import MojoDEC; this driver does,
as the C++ drivers include geometry-central. Run from ../MojoDEC (it
needs MojoDEC's NuMojo build):

    pixi run numojo
    pixi run mojo run -I . -I build \\
        ../mogeometry/tests/data/mojodec/export.mojo \\
        ../mogeometry/tests/data/geometry/reference.txt \\
        ../mogeometry/tests/data/mojodec/reference.txt

Output, one record per mesh:

    mesh NAME
    edges E A0 B0 A1 B1 ...          (sc[1].simplices: sorted vertex pairs)
    faces F A0 B0 C0 P0 ...          (sc[2].simplices, sorted, and parity)
    star0 V X0 X1 ...                (sc[k].star's diagonal, by simplex)
    star1 E ...
    star2 F ...
    d0 N R0 C0 X0 ...                (stored entries, row by row)
    d1 N ...
    laplacian N ...                  (d0^T star1 d0)
    end

Integers are decimal; every double is its bit pattern (a decimal int64).
"""

from std.memory import bitcast
from std.sys import argv

from mojodec import SimplicialComplex
from mojodec.core.utils import int_array_from_rows
from molina import real_array
from molina.sparse import CSRMatrix


def _bits(x: Float64) -> String:
    """Returns the bit pattern of `x` as a decimal integer."""
    return String(Int(bitcast[.int64](x)))


def _float(word: StringSpan) raises -> Float64:
    """Returns the double whose bit pattern is the decimal integer `word`."""
    return bitcast[.float64](Int64(atol(word)))


def _matrix(name: String, a: CSRMatrix) -> String:
    """Returns a matrix record: its name, its number of stored entries, and
    each entry's row, column, and value."""
    var out = String(name, " ", a.nnz())
    for r in range(a.nrows):
        for p in range(a.indptr[r], a.indptr[r + 1]):
            out += String(" ", r, " ", a.indices[p], " ", _bits(a.data[p]))
    return out


def _export(
    name: String, faces: List[List[Int]], positions: List[Float64]
) raises -> String:
    """Returns one mesh's record: its simplices, Hodge stars, `d0`, `d1`,
    and Laplacian, from MojoDEC's `SimplicialComplex`."""
    var nv = len(positions) // 3
    var vertices = real_array(nv, 3)
    for i in range(len(positions)):
        # SAFETY: `positions` holds whole points, so `vertices` has as many
        # entries.
        vertices.unsafe_set(i, positions[i])
    var sc = SimplicialComplex(vertices, int_array_from_rows(faces, 3))
    var out = String("mesh ", name, "\n")
    ref edges = sc[1].simplices
    out += String("edges ", sc[1].num_simplices)
    for i in range(2 * sc[1].num_simplices):
        # SAFETY: `edges` has two vertices per edge.
        out += String(" ", Int(edges.unsafe_get(i)))
    out += "\n"
    ref tris = sc[2].simplices
    out += String("faces ", sc[2].num_simplices)
    for i in range(sc[2].num_simplices):
        for j in range(3):
            # SAFETY: `tris` has three vertices per triangle, and there is a
            # parity for each.
            out += String(" ", Int(tris.unsafe_get(3 * i + j)))
        out += String(" ", Int(sc[2].simplex_parity.unsafe_get(i)))
    out += "\n"
    for k in range(3):
        ref star = sc[k].star.values
        out += String("star", k, " ", len(star))
        for x in star:
            out += String(" ", _bits(x))
        out += "\n"
    out += _matrix("d0", sc[0].d) + "\n"
    out += _matrix("d1", sc[1].d) + "\n"
    var d0 = sc[0].d.copy()
    var lap = d0.transpose() @ (CSRMatrix.diag(sc[1].star.values) @ d0)
    out += _matrix("laplacian", lap) + "\nend\n"
    return out


def main() raises:
    """Exports each unmutated triangle mesh of the reference file named by
    the first argument to the file named by the second."""
    var args = argv()
    var text: String
    with open(String(args[1]), "r") as f:
        text = f.read()
    var lines = text.splitlines()
    var out = String()
    var i = 0
    while i < len(lines):
        var w = List(lines[i].split(" "))
        i += 1
        if w[0] != "mesh":
            continue
        var name = String(w[1])
        var faces = List[List[Int]]()
        var positions = List[Float64]()
        var mutated = False
        var triangles = True
        while lines[i] != "end":
            var x = List(lines[i].split(" "))
            i += 1
            match x[0]:
                case "faces":
                    for _ in range(atol(x[1])):
                        var y = List(lines[i].split(" "))
                        i += 1
                        triangles = triangles and atol(y[0]) == 3
                        var face = List[Int]()
                        for k in range(1, len(y)):
                            face.append(atol(y[k]))
                        faces.append(face^)
                case "positions":
                    for k in range(atol(x[1])):
                        positions.append(_float(x[2 + k]))
                case "split" | "flip" | "collapse":
                    mutated = True
                case _:
                    pass
        i += 1
        if triangles and not mutated:
            out += _export(name, faces, positions)
            print("exported", name)
    with open(String(args[2]), "w") as f:
        f.write(out)
