# ===----------------------------------------------------------------------=== #
# mogeometry: tests of the direction fields (smoothest, boundary aligned,
# curvature aligned, and their singularity indices) against
# geometry-central (tests/data/direction_fields/) and exact answers.
# ===----------------------------------------------------------------------=== #

from std.memory import bitcast
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from mogeometry import (
    EdgeData,
    EdgeLengthGeometry,
    FaceData,
    ManifoldSurfaceMesh,
    Quantity,
    Vector2,
    Vector3,
    VertexData,
    VertexPositionGeometry,
    compute_curvature_aligned_face_direction_field,
    compute_curvature_aligned_vertex_direction_field,
    compute_face_index,
    compute_smoothest_boundary_aligned_face_direction_field,
    compute_smoothest_boundary_aligned_vertex_direction_field,
    compute_smoothest_face_direction_field,
    compute_smoothest_vertex_direction_field,
    compute_vertex_index,
    make_manifold_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
)
from mogeometry.errors import GeometryError

comptime REFERENCE = "tests/data/direction_fields/reference.txt"
comptime EPS = 2.220446049250313e-16


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


def _bits(word: StringSpan) raises -> Float64:
    return bitcast[.float64](Int64(atol(word)))


struct Field(Copyable, Movable):
    var kind: String
    """`smoothest`, `boundary`, or `curvature`, then `_vertex` or
    `_face`."""
    var n_sym: Int
    var threw: Bool
    var stride: Int
    var vecs: List[Vector2]
    var index: List[Tuple[Int, Int]]
    """The nonzero indices: (element in mesh order, index)."""

    def __init__(out self, kind: String, n_sym: Int):
        self.kind = kind
        self.n_sym = n_sym
        self.threw = False
        self.stride = 1
        self.vecs = List[Vector2]()
        self.index = List[Tuple[Int, Int]]()


struct MeshCase(Copyable, Movable):
    var name: String
    var file: String
    var faces: List[List[Int]]
    var positions: List[Vector3]
    var fields: List[Field]

    def __init__(out self, name: String):
        self.name = name
        self.file = String()
        self.faces = List[List[Int]]()
        self.positions = List[Vector3]()
        self.fields = List[Field]()


def _cases() raises -> List[MeshCase]:
    var out = List[MeshCase]()
    var text: String
    with open(REFERENCE, "r") as f:
        text = f.read()
    var lines = text.splitlines()
    var i = 0
    while i < len(lines):
        var w = List(lines[i].split(" "))
        i += 1
        if w[0] != "mesh":
            raise Error(t"unexpected line: {w[0]}")
        var c = MeshCase(String(w[1]))
        while True:
            var x = List(lines[i].split(" "))
            i += 1
            match x[0]:
                case "end":
                    break
                case "file":
                    c.file = String(x[1])
                case "faces":
                    for _ in range(atol(x[1])):
                        var y = List(lines[i].split(" "))
                        i += 1
                        var face = List[Int]()
                        for k in range(1, len(y)):
                            face.append(atol(y[k]))
                        c.faces.append(face^)
                case "positions":
                    for k in range(atol(x[1]) // 3):
                        c.positions.append(
                            Vector3(
                                _bits(x[2 + 3 * k]),
                                _bits(x[3 + 3 * k]),
                                _bits(x[4 + 3 * k]),
                            )
                        )
                case "field":
                    var fd = Field(String(x[1]), atol(x[2]))
                    var y = List(lines[i].split(" "))
                    i += 1
                    if y[0] == "threw":
                        fd.threw = True
                    else:
                        fd.stride = atol(y[1])
                        for j in range(atol(y[2])):
                            fd.vecs.append(
                                Vector2(
                                    _bits(y[3 + 2 * j]), _bits(y[4 + 2 * j])
                                )
                            )
                        var z = List(lines[i].split(" "))
                        i += 1
                        for j in range(atol(z[1])):
                            fd.index.append(
                                (atol(z[2 + 2 * j]), atol(z[3 + 2 * j]))
                            )
                    c.fields.append(fd^)
                case _:
                    raise Error(t"unexpected line: {x[0]}")
        out.append(c^)
    return out^


def _geometry(c: MeshCase) raises -> VertexPositionGeometry:
    if c.file:
        return read_manifold_surface_mesh(c.file)
    return make_manifold_surface_mesh_and_geometry(c.faces, c.positions)


# ===----------------------------------------------------------------------=== #
# Computing a field
# ===----------------------------------------------------------------------=== #


struct Result(Movable):
    var vecs: List[Vector2]
    """The field, at every element in mesh order."""
    var index: List[Int]
    """Its index, at every element of the other kind in mesh order."""

    def __init__(out self):
        self.vecs = List[Vector2]()
        self.index = List[Int]()


def _vertex_field(
    mut geom: VertexPositionGeometry, kind: String, n: Int
) raises GeometryError -> VertexData[Vector2]:
    if kind == "smoothest_vertex":
        return compute_smoothest_vertex_direction_field(geom, n)
    if kind == "boundary_vertex":
        return compute_smoothest_boundary_aligned_vertex_direction_field(
            geom, n
        )
    return compute_curvature_aligned_vertex_direction_field(geom, n)


def _face_field(
    mut geom: VertexPositionGeometry, kind: String, n: Int
) raises GeometryError -> FaceData[Vector2]:
    if kind == "smoothest_face":
        return compute_smoothest_face_direction_field(geom, n)
    if kind == "boundary_face":
        return compute_smoothest_boundary_aligned_face_direction_field(geom, n)
    return compute_curvature_aligned_face_direction_field(geom, n)


def _compute(
    mut geom: VertexPositionGeometry, kind: String, n: Int
) raises GeometryError -> Result:
    var out = Result()
    if kind.endswith("_vertex"):
        var f = _vertex_field(geom, kind, n)
        var idx = compute_face_index(geom, f, n)
        for v in geom.mesh().vertices():
            out.vecs.append(f[v])
        for fc in geom.mesh().faces():
            out.index.append(idx[fc])
    else:
        var f = _face_field(geom, kind, n)
        var idx = compute_vertex_index(geom, f, n)
        for fc in geom.mesh().faces():
            out.vecs.append(f[fc])
        for v in geom.mesh().vertices():
            out.index.append(idx[v])
    return out^


def _phase(got: List[Vector2], expected: Field) -> Vector2:
    """Returns the global rotation `c` best taking the reference to `got`
    (`got ~ c ref`): the normalized sum of `got conj(ref)`."""
    var s = Vector2.zero()
    var j = 0
    for k in range(len(got)):
        if k % expected.stride == 0:
            s += got[k] * expected.vecs[j].conj()
            j += 1
    return s.unit()


# Tolerances in roundoffs of the unit vectors, by alignment. Each vector is
# a solution entry divided by its length, so its error is the solution's
# relative to that entry: large where the field is small, which it is near
# its singularities (most of the worst cases touch one). Face fields are in
# the face frames, which the port lays out by the law of cosines and
# geometry-central by `sqrt(l^2 - h^2)` (AGENTS.md, Testing), so they
# differ more than vertex fields (vertex worst: 14414, 64, 676). Observed
# worst cases in comments.
comptime SMOOTHEST_TOLERANCE = 65536.0  # 46859, spot face
comptime BOUNDARY_TOLERANCE = 8192.0  # 4762, wavy_grid face
comptime CURVATURE_TOLERANCE = 262144.0  # 84733, spot face


def _tolerance(kind: String) -> Float64:
    if kind.startswith("smoothest"):
        return SMOOTHEST_TOLERANCE
    if kind.startswith("boundary"):
        return BOUNDARY_TOLERANCE
    return CURVATURE_TOLERANCE


def _is_degenerate(mesh_name: String, fd: Field) -> Bool:
    """Returns whether `fd` is the one field whose smallest eigenvalue is
    double (see reference.cpp): any field of the eigenspace is smoothest."""
    return (
        mesh_name == "regular_torus"
        and fd.kind == "smoothest_face"
        and fd.n_sym == 4
    )


def test_direction_fields_match_geometry_central() raises:
    """Every field of every mesh: smoothest (compared up to a global
    rotation, against geometry-central's iteration run to convergence),
    boundary aligned, and curvature aligned, at vertices and in faces,
    for 1, 2, and 4 directions (curvature: 2 and 4; 3 raises); their
    indices, exactly; and on the closed meshes the indices sum to `n_sym`
    times the Euler characteristic (Poincare-Hopf)."""
    var worst = Dict[String, Float64]()
    for c in _cases():
        var geom = _geometry(c)
        ref mesh = geom.mesh()
        var chi = mesh.n_vertices() - mesh.n_edges() + mesh.n_faces()
        for fd in c.fields:
            var label = String(c.name, " ", fd.kind, " ", fd.n_sym, ": ")
            if fd.threw:
                with assert_raises[GeometryError]():
                    _ = _compute(geom, fd.kind, fd.n_sym)
                continue
            var got = _compute(geom, fd.kind, fd.n_sym)
            if not mesh.has_boundary():
                var total = 0
                for i in got.index:
                    total += i
                assert_equal(total, fd.n_sym * chi, label)
            if _is_degenerate(c.name, fd):
                continue
            var c_rot = Vector2(1.0, 0.0)
            if fd.kind.startswith("smoothest"):
                c_rot = _phase(got.vecs, fd)
            var j = 0
            for k in range(len(got.vecs)):
                if k % fd.stride == 0:
                    var d = (got.vecs[k] - c_rot * fd.vecs[j]).norm() / EPS
                    worst[fd.kind] = max(worst.get(fd.kind, 0.0), d)
                    assert_true(
                        d <= _tolerance(fd.kind),
                        String(t"{label}{d} roundoffs at {k}"),
                    )
                    j += 1
            assert_equal(j, len(fd.vecs), label)
            var nonzero = List[Tuple[Int, Int]]()
            for k in range(len(got.index)):
                if got.index[k] != 0:
                    nonzero.append((k, got.index[k]))
            assert_equal(len(nonzero), len(fd.index), label)
            for k in range(len(nonzero)):
                assert_equal(nonzero[k][0], fd.index[k][0], label)
                assert_equal(nonzero[k][1], fd.index[k][1], label)
    for e in worst.items():
        print("   ", e.key, "worst:", e.value, "roundoffs")


# ===----------------------------------------------------------------------=== #
# Exact answers
# ===----------------------------------------------------------------------=== #


def _periodic(d: Int, n: Int) -> Int:
    """Returns `d` modulo `n`, in `[-n/2, n/2)`."""
    return (d + n + n // 2) % n - n // 2


def _flat_torus(n: Int, h: Float64) raises -> EdgeLengthGeometry:
    """Builds a flat torus: an `n x n` periodic grid of squares of side
    `h`, each cut into two right triangles, by its edge lengths. Its
    connection has no holonomy, and every vertex has the same dual area."""
    var faces = List[List[Int]]()
    for i in range(n):
        for j in range(n):
            var a = i * n + j
            var b = ((i + 1) % n) * n + j
            var c = ((i + 1) % n) * n + (j + 1) % n
            var d = i * n + (j + 1) % n
            faces.append([a, b, c])
            faces.append([a, c, d])
    var mesh = ManifoldSurfaceMesh(faces)
    var lengths = EdgeData[Float64](mesh, 0.0)
    for e in mesh.edges():
        var he = mesh.halfedge(e)
        var u = mesh.vertex(he).index()
        var w = mesh.tip_vertex(he).index()
        var d = Vector2(
            Float64(_periodic(w // n - u // n, n)) * h,
            Float64(_periodic(w % n - u % n, n)) * h,
        )
        lengths[e] = d.norm()
    return EdgeLengthGeometry(mesh^, lengths^)


def test_smoothest_fields_on_flat_torus_are_parallel() raises:
    """On a flat torus the parallel fields have zero energy (the shift
    aside), so the smoothest field is parallel: each vector is its
    neighbor's carried across the edge, to roundoff in faces (whose mass
    is diagonal, the face areas, all equal here), for any number of
    directions; and it has no singularities. The geometry has only edge
    lengths."""
    var geom = _flat_torus(10, 0.3)
    geom.require[Quantity.TRANSPORT_VECTORS_ALONG_HALFEDGE]()
    geom.require[Quantity.TRANSPORT_VECTORS_ACROSS_HALFEDGE]()
    for n in [1, 2, 4]:
        var p = Float64(n)
        var vf = compute_smoothest_vertex_direction_field(geom, n)
        var ff = compute_smoothest_face_direction_field(geom, n)
        var fi = compute_face_index(geom, vf, n)
        var vi = compute_vertex_index(geom, ff, n)
        ref mesh = geom.mesh()
        ref along = geom.transport_vectors_along_halfedge()
        ref across = geom.transport_vectors_across_halfedge()
        var worst_vertex = 0.0
        var worst_face = 0.0
        for he in mesh.halfedges():
            var carried = along[he].pow(p) * vf[mesh.vertex(he)]
            worst_vertex = max(
                worst_vertex, (carried - vf[mesh.tip_vertex(he)]).norm()
            )
            var moved = across[he].pow(p) * ff[mesh.face(he)]
            worst_face = max(
                worst_face, (moved - ff[mesh.face(mesh.twin(he))]).norm()
            )
        # the vertex mass mixes neighboring tangent bases (it is the scalar
        # Galerkin mass applied to complex entries), so the 1e-9 shift moves
        # the vertex field off parallel by about 1e-10 (observed 2.1e-10)
        assert_true(worst_vertex <= 1e-9, String(t"{n}: {worst_vertex}"))
        assert_true(worst_face <= 16 * EPS, String(t"{n}: {worst_face}"))
        for f in mesh.faces():
            assert_equal(fi[f], 0)
            assert_true(abs(ff[f].norm() - 1.0) <= 2 * EPS)
        for v in mesh.vertices():
            assert_equal(vi[v], 0)
            assert_true(abs(vf[v].norm() - 1.0) <= 2 * EPS)
    geom.unrequire[Quantity.TRANSPORT_VECTORS_ALONG_HALFEDGE]()
    geom.unrequire[Quantity.TRANSPORT_VECTORS_ACROSS_HALFEDGE]()


def test_index_ignores_a_global_rotation() raises:
    """The index compares neighboring vectors, so rotating a whole field
    (its `n`-th power by any angle) leaves it unchanged."""
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var vf = compute_smoothest_vertex_direction_field(geom, 2)
    var ff = compute_smoothest_face_direction_field(geom, 2)
    var turn = Vector2.from_angle(2.0)
    var vf2 = VertexData[Vector2](geom.mesh(), Vector2.zero())
    for v in geom.mesh().vertices():
        vf2[v] = turn * vf[v]
    var ff2 = FaceData[Vector2](geom.mesh(), Vector2.zero())
    for f in geom.mesh().faces():
        ff2[f] = turn * ff[f]
    var a = compute_face_index(geom, vf, 2)
    var b = compute_face_index(geom, vf2, 2)
    var nonzero = 0
    for f in geom.mesh().faces():
        assert_equal(a[f], b[f])
        if a[f] != 0:
            nonzero += 1
    assert_true(nonzero > 0)
    var c = compute_vertex_index(geom, ff, 2)
    var d = compute_vertex_index(geom, ff2, 2)
    for v in geom.mesh().vertices():
        assert_equal(c[v], d[v])


def test_direction_field_errors() raises:
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = compute_smoothest_vertex_direction_field(geom, 0)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = compute_smoothest_face_direction_field(geom, -2)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = compute_smoothest_boundary_aligned_vertex_direction_field(geom)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = compute_smoothest_boundary_aligned_face_direction_field(geom)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = compute_curvature_aligned_vertex_direction_field(geom, 1)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = compute_curvature_aligned_face_direction_field(geom, 3)
    var field = VertexData[Vector2](geom.mesh(), Vector2(1.0, 0.0))
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = compute_face_index(geom, field, 0)
    var face_field = FaceData[Vector2](geom.mesh(), Vector2(1.0, 0.0))
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = compute_vertex_index(geom, face_field, 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
