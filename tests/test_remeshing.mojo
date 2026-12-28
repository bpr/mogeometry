# ===----------------------------------------------------------------------=== #
# mogeometry: tests of remeshing against geometry-central
# (tests/data/remeshing/) and exact answers.
# ===----------------------------------------------------------------------=== #

from std.math import cos, sin
from std.memory import bitcast
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)

from mogeometry import (
    Edge,
    EdgeData,
    Halfedge,
    ManifoldSurfaceMesh,
    MutationManager,
    MutationPolicy,
    Quantity,
    RemeshBoundaryCondition,
    RemeshOptions,
    RemeshSmoothStyle,
    Vector3,
    Vertex,
    VertexData,
    VertexPositionGeometry,
    adjust_edge_lengths,
    fix_delaunay,
    make_manifold_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
    remesh,
    smooth_by_circumcenter,
    smooth_by_laplacian,
)
from mogeometry.errors import GeometryError

comptime REFERENCE = "tests/data/remeshing/reference.txt"
comptime EPS = 2.220446049250313e-16
comptime PI = 3.141592653589793
comptime TOLERANCE = 64.0
"""Roundoffs of the mesh's size (its largest coordinate) for positions after
one smoothing step or edge length adjustment."""
comptime REMESH_TOLERANCE = 4096.0
"""The same after a whole remesh (up to 10 rounds of smoothing, each
spreading the last round's differences)."""


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


def _bits(word: StringSpan) raises -> Float64:
    return bitcast[.float64](Int64(atol(word)))


struct Result(Copyable, Movable):
    var kind: String
    var value: Float64
    var faces: List[List[Int]]
    var edges: List[Int]
    var positions: List[Vector3]

    def __init__(out self, kind: String):
        self.kind = kind
        self.value = 0.0
        self.faces = List[List[Int]]()
        self.edges = List[Int]()
        self.positions = List[Vector3]()


struct MeshCase(Copyable, Movable):
    var name: String
    var file: String
    var faces: List[List[Int]]
    var positions: List[Vector3]
    var results: List[Result]

    def __init__(out self, name: String):
        self.name = name
        self.file = String()
        self.faces = List[List[Int]]()
        self.positions = List[Vector3]()
        self.results = List[Result]()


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
                    c.positions = _positions_of(String(lines[i - 1]))
                case "result":
                    var r = Result(String(x[1]))
                    while True:
                        var y = List(lines[i].split(" "))
                        i += 1
                        match y[0]:
                            case "done":
                                break
                            case "value":
                                r.value = _bits(y[1])
                            case "faces":
                                for _ in range(atol(y[1])):
                                    var z = List(lines[i].split(" "))
                                    i += 1
                                    var face = List[Int]()
                                    for k in range(1, len(z)):
                                        face.append(atol(z[k]))
                                    r.faces.append(face^)
                            case "edges":
                                for k in range(atol(y[1])):
                                    r.edges.append(atol(y[2 + k]))
                            case "positions":
                                r.positions = _positions_of(
                                    String(lines[i - 1])
                                )
                            case _:
                                raise Error(t"unexpected line: {y[0]}")
                    c.results.append(r^)
                case _:
                    raise Error(t"unexpected line: {x[0]}")
        out.append(c^)
    return out^


def _positions_of(line: String) raises -> List[Vector3]:
    var words = List(line.split(" "))
    var out = List[Vector3]()
    for k in range(atol(words[1]) // 3):
        out.append(
            Vector3(
                _bits(words[2 + 3 * k]),
                _bits(words[3 + 3 * k]),
                _bits(words[4 + 3 * k]),
            )
        )
    return out^


def _geometry(c: MeshCase) raises -> VertexPositionGeometry:
    if c.file:
        return read_manifold_surface_mesh(c.file)
    return make_manifold_surface_mesh_and_geometry(c.faces, c.positions)


# ===----------------------------------------------------------------------=== #
# Helpers
# ===----------------------------------------------------------------------=== #


def _positions(mut geom: VertexPositionGeometry) raises -> List[Vector3]:
    """The positions by vertex index (the mesh compressed)."""
    geom.require[Quantity.VERTEX_POSITIONS]()
    var out = List[Vector3]()
    for v in geom.mesh().vertices():
        out.append(geom.vertex_positions()[v])
    geom.unrequire[Quantity.VERTEX_POSITIONS]()
    return out^


def _edges(mesh: ManifoldSurfaceMesh) -> List[Int]:
    var out = List[Int]()
    for e in mesh.edges():
        var h = mesh.halfedge(e)
        out.append(mesh.tail_vertex(h).index())
        out.append(mesh.tip_vertex(h).index())
    return out^


def _size(points: List[Vector3]) -> Float64:
    var s = 1.0
    for p in points:
        s = max(s, abs(p.x), abs(p.y), abs(p.z))
    return s


def _worst(a: List[Vector3], b: List[Vector3]) raises -> Float64:
    """The largest coordinate difference, in roundoffs of the larger size."""
    assert_equal(len(a), len(b))
    var worst = 0.0
    for i in range(len(a)):
        var d = a[i] - b[i]
        worst = max(worst, abs(d.x), abs(d.y), abs(d.z))
    return worst / (EPS * max(_size(a), _size(b)))


def _boundary_condition(name: String) raises -> RemeshBoundaryCondition:
    if name.endswith("fixed"):
        return RemeshBoundaryCondition.FIXED
    if name.endswith("tangential"):
        return RemeshBoundaryCondition.TANGENTIAL
    return RemeshBoundaryCondition.FREE


def _run(mut geom: VertexPositionGeometry, kind: String) raises -> Float64:
    """Runs the reference driver's query `kind`; returns its value."""
    if kind == "fix_delaunay":
        return Float64(fix_delaunay(geom))
    if kind.startswith("laplacian_"):
        if kind == "laplacian_half":
            return smooth_by_laplacian(
                geom, 0.5, RemeshBoundaryCondition.TANGENTIAL
            )
        return smooth_by_laplacian(geom, 1.0, _boundary_condition(kind))
    if kind.startswith("circumcenter_"):
        return smooth_by_circumcenter(geom, 1.0, _boundary_condition(kind))
    if kind == "adjust":
        return 1.0 if adjust_edge_lengths(geom) else 0.0
    if kind == "adjust_fine":
        return 1.0 if adjust_edge_lengths(
            geom, RemeshOptions(target_edge_length=-0.6)
        ) else 0.0
    if kind == "adjust_curvature":
        return 1.0 if adjust_edge_lengths(
            geom,
            RemeshOptions(
                curvature_adaptation=0.1,
                boundary_condition=RemeshBoundaryCondition.FREE,
            ),
        ) else 0.0
    match kind:
        case "remesh":
            remesh(geom)
        case "remesh_laplacian_fixed":
            remesh(
                geom,
                RemeshOptions(
                    target_edge_length=-0.8,
                    smooth_style=RemeshSmoothStyle.LAPLACIAN,
                    boundary_condition=RemeshBoundaryCondition.FIXED,
                ),
            )
        case "remesh_curvature":
            remesh(
                geom,
                RemeshOptions(
                    target_edge_length=-1.2,
                    curvature_adaptation=0.1,
                    boundary_condition=RemeshBoundaryCondition.FREE,
                    max_iterations=5,
                ),
            )
        case _:
            raise Error(t"unknown query {kind}")
    return 0.0


def _grid(
    n: Int, m: Int, jitter: Float64 = 0.0, scale: Float64 = 1.0
) raises -> VertexPositionGeometry:
    """A flat unit square, `n` by `m` vertices, triangulated along one
    diagonal; the interior and the sides jittered (the corners exact)."""
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    for i in range(n):
        for j in range(m):
            var x = Float64(i) / Float64(n - 1)
            var y = Float64(j) / Float64(m - 1)
            if i != 0 and i != n - 1:
                x += (
                    jitter
                    * sin(7.1 * Float64(i) + 3.3 * Float64(j))
                    / Float64(n - 1)
                )
            if j != 0 and j != m - 1:
                y += (
                    jitter
                    * cos(5.3 * Float64(i) + 2.9 * Float64(j))
                    / Float64(m - 1)
                )
            ps.append(Vector3(scale * x, scale * y, 0.0))
    for i in range(n - 1):
        for j in range(m - 1):
            var a = i * m + j
            faces.append([a, a + m, a + m + 1])
            faces.append([a, a + m + 1, a + 1])
    return make_manifold_surface_mesh_and_geometry(faces, ps)


def _torus(n: Int, m: Int, scale: Float64) raises -> VertexPositionGeometry:
    """The reference's jittered torus, scaled."""
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    for i in range(n):
        for j in range(m):
            var a = i * m + j
            var b = ((i + 1) % n) * m + j
            var c = ((i + 1) % n) * m + (j + 1) % m
            var d = i * m + (j + 1) % m
            faces.append([a, b, c])
            faces.append([a, c, d])
            var u = (
                2
                * PI
                * (Float64(i) + 0.3 * sin(7.3 * Float64(i) + 3.1 * Float64(j)))
                / Float64(n)
            )
            var v = (
                2
                * PI
                * (Float64(j) + 0.3 * cos(5.1 * Float64(i) + 2.3 * Float64(j)))
                / Float64(m)
            )
            ps.append(
                scale
                * Vector3(
                    (1 + 0.4 * cos(v)) * cos(u),
                    (1 + 0.4 * cos(v)) * sin(u),
                    0.4 * sin(v),
                )
            )
    return make_manifold_surface_mesh_and_geometry(faces, ps)


def _area(mut geom: VertexPositionGeometry) raises -> Float64:
    var a = 0.0
    for f in geom.mesh().faces():
        a += geom.face_area(f)
    return a


def _mean_edge_length(geom: VertexPositionGeometry) -> Float64:
    var s = 0.0
    for e in geom.mesh().edges():
        s += geom.edge_length(e)
    return s / Float64(geom.mesh().n_edges())


# ===----------------------------------------------------------------------=== #
# Tests
# ===----------------------------------------------------------------------=== #


def test_matches_geometry_central() raises:
    var worst_step = 0.0
    var worst_remesh = 0.0
    for c in _cases():
        for r in c.results:
            var geom = _geometry(c)
            var value = _run(geom, r.kind)
            var label = String(c.name, " ", r.kind)
            assert_equal(geom.mesh().get_face_vertex_list(), r.faces, label)
            assert_equal(_edges(geom.mesh()), r.edges, label)
            var d = _worst(_positions(geom), r.positions)
            if r.kind.startswith("remesh"):
                worst_remesh = max(worst_remesh, d)
                assert_true(d <= REMESH_TOLERANCE, String(t"{label}: {d}"))
            else:
                worst_step = max(worst_step, d)
                assert_true(d <= TOLERANCE, String(t"{label}: {d}"))
            if r.kind.startswith("laplacian") or r.kind.startswith(
                "circumcenter"
            ):
                assert_almost_equal(
                    value,
                    r.value,
                    atol=TOLERANCE * EPS * _size(r.positions),
                    rtol=0,
                    msg=label,
                )
            elif not r.kind.startswith("remesh"):
                assert_equal(value, r.value, label)
    print(
        "worst position difference (roundoffs): one step",
        worst_step,
        "remesh",
        worst_remesh,
    )


def test_fixed_boundary_is_kept() raises:
    # Under FIXED, every boundary vertex stays where it was (none collapsed
    # away), so a flat square keeps its corners and its area (geometry-
    # central's collapses cut all four corners off)
    var geom = _grid(9, 9, 0.2)
    var boundary = List[Vector3]()
    geom.require[Quantity.VERTEX_POSITIONS]()
    for v in geom.mesh().vertices():
        if geom.mesh().is_boundary(v):
            boundary.append(geom.vertex_positions()[v])
    geom.unrequire[Quantity.VERTEX_POSITIONS]()
    remesh(
        geom,
        RemeshOptions(
            target_edge_length=0.3,
            boundary_condition=RemeshBoundaryCondition.FIXED,
        ),
    )
    var after = _positions(geom)
    for p in boundary:
        var found = False
        for q in after:
            if q.x == p.x and q.y == p.y and q.z == p.z:
                found = True
        assert_true(found, String(t"boundary vertex lost: {p}"))
    for v in geom.mesh().vertices():
        var p = after[v.index()]
        assert_equal(p.z, 0.0)
        if geom.mesh().is_boundary(v):
            assert_true(
                p.x == 0.0 or p.x == 1.0 or p.y == 0.0 or p.y == 1.0,
                String(t"off the square: {p}"),
            )
    assert_almost_equal(_area(geom), 1.0, atol=1e-13, rtol=0)
    geom.mesh().validate_connectivity()


def test_tangential_and_free_stay_in_the_plane() raises:
    # A flat mesh stays flat under the other boundary conditions too (every
    # move is within the tangent plane or along the boundary)
    for bc in [
        RemeshBoundaryCondition.TANGENTIAL,
        RemeshBoundaryCondition.FREE,
    ]:
        var geom = _grid(9, 9, 0.2)
        remesh(
            geom, RemeshOptions(target_edge_length=0.3, boundary_condition=bc)
        )
        var ps = _positions(geom)
        for p in ps:
            assert_equal(p.z, 0.0)
        geom.mesh().validate_connectivity()


def test_delaunay() raises:
    # After fix_delaunay every interior edge's opposite angles sum to at
    # most pi; a regular grid of right triangles, already Delaunay (each
    # quad cocircular), is left alone (geometry-central's float test flips
    # every diagonal)
    var regular = _grid(6, 6)
    assert_equal(fix_delaunay(regular), 0)
    for c in _cases():
        var geom = _geometry(c)
        _ = fix_delaunay(geom)
        ref mesh = geom.mesh()
        for e in mesh.edges():
            if mesh.is_boundary(e):
                continue
            var he = mesh.halfedge(e)
            var a = geom.corner_angle(mesh.corner(mesh.next(mesh.next(he))))
            var b = geom.corner_angle(
                mesh.corner(mesh.next(mesh.next(mesh.twin(he))))
            )
            assert_true(a + b <= PI + 1e-12)


def test_scale_invariance() raises:
    # The rounds and decisions do not depend on the mesh's scale
    # (geometry-central's stopping test does: at scale 100 it ran 10 rounds,
    # at scale 1 five)
    var base = _torus(16, 10, 1.0)
    remesh(base, RemeshOptions(target_edge_length=0.25))
    var base_faces = base.mesh().get_face_vertex_list()
    var base_ps = _positions(base)
    for scale in [0.01, 100.0]:
        var geom = _torus(16, 10, scale)
        remesh(geom, RemeshOptions(target_edge_length=0.25 * scale))
        assert_equal(geom.mesh().get_face_vertex_list(), base_faces)
        var ps = _positions(geom)
        var worst = 0.0
        for i in range(len(ps)):
            var d = ps[i] / scale - base_ps[i]
            worst = max(worst, abs(d.x), abs(d.y), abs(d.z))
        assert_true(worst < 1e-10, String(t"{scale}: {worst}"))


def test_target_length() raises:
    # remesh brings the mean edge length near the target, refining or
    # coarsening (edges between half and 1.5 times the target are left
    # alone, so coarsening stops short of it)
    for target in [0.02, 0.08]:
        var geom = read_manifold_surface_mesh("tests/meshes/spot.ply")
        remesh(geom, RemeshOptions(target_edge_length=target))
        var ratio = _mean_edge_length(geom) / target
        print("spot, target", target, ": mean edge length / target", ratio)
        assert_true(0.7 < ratio and ratio < 1.3, String(t"{target}: {ratio}"))
        geom.mesh().validate_connectivity()
        assert_equal(geom.mesh().euler_characteristic(), 2)


def test_curvature_adaptation_every_round() raises:
    # The curvature is current in each call: a second adjustment still
    # refines (geometry-central's stale cache gives NaN targets near the
    # first call's new vertices, which then never change); and the curved
    # parts get shorter edges than the flat ones
    var geom = _torus(16, 10, 1.0)
    var options = RemeshOptions(
        target_edge_length=0.12, curvature_adaptation=1.0
    )
    assert_true(adjust_edge_lengths(geom, options))
    var n = geom.mesh().n_vertices()
    assert_true(adjust_edge_lengths(geom, options))
    assert_true(geom.mesh().n_vertices() > n)
    geom.mesh().validate_connectivity()


struct _Count(MutationPolicy):
    var splits: Int
    var collapses: Int
    var flips: Int
    var moves: Int

    def __init__(out self):
        self.splits = 0
        self.collapses = 0
        self.flips = 0
        self.moves = 0

    def after_edge_split(
        mut self,
        mesh: ManifoldSurfaceMesh,
        he1: Halfedge,
        he2: Halfedge,
        t: Float64,
    ) raises:
        self.splits += 1

    def after_edge_collapse(
        mut self, mesh: ManifoldSurfaceMesh, v: Vertex, t: Float64
    ) raises:
        self.collapses += 1

    def after_edge_flip(mut self, mesh: ManifoldSurfaceMesh, e: Edge) raises:
        self.flips += 1

    def before_vertex_reposition(
        mut self, mesh: ManifoldSurfaceMesh, v: Vertex, offset: Vector3
    ) raises:
        self.moves += 1


def test_through_a_manager() raises:
    # The policy sees every change: the vertex count is the splits less the
    # collapses
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var n = geom.mesh().n_vertices()
    var mm = MutationManager(_Count())
    remesh(geom, mm, RemeshOptions(target_edge_length=-0.7))
    assert_equal(
        geom.mesh().n_vertices(), n + mm.policy.splits - mm.policy.collapses
    )
    assert_true(mm.policy.flips > 0 and mm.policy.moves > 0)

    # Constraints: nothing may flip, move, split, or collapse
    var other = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var faces = other.mesh().get_face_vertex_list()
    var ps = _positions(other)
    var frozen = MutationManager()
    frozen.set_flippable_edges(EdgeData[Bool](other.mesh(), False), False)
    frozen.set_splittable_edges(EdgeData[Bool](other.mesh(), False), False)
    frozen.set_collapsible_edges(EdgeData[Bool](other.mesh(), False), False)
    frozen.set_repositionable_vertices(
        VertexData[Bool](other.mesh(), False), False
    )
    assert_equal(fix_delaunay(other, frozen), 0)
    assert_equal(smooth_by_laplacian(other, frozen), 0.0)
    assert_equal(smooth_by_circumcenter(other, frozen), 0.0)
    assert_false(
        adjust_edge_lengths(
            other, frozen, RemeshOptions(target_edge_length=-0.5)
        )
    )
    assert_false(
        adjust_edge_lengths(other, frozen, RemeshOptions(target_edge_length=-3))
    )
    remesh(other, frozen)
    assert_equal(other.mesh().get_face_vertex_list(), faces)
    var after = _positions(other)
    for i in range(len(ps)):
        assert_true(after[i] == ps[i])


def test_errors() raises:
    var quads = make_manifold_surface_mesh_and_geometry(
        [[0, 1, 2, 3]],
        [
            Vector3(0, 0, 0),
            Vector3(1, 0, 0),
            Vector3(1, 1, 0),
            Vector3(0, 1, 0),
        ],
    )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        remesh(quads)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = fix_delaunay(quads)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = smooth_by_laplacian(quads)
    var geom = _grid(4, 4)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        remesh(geom, RemeshOptions(target_edge_length=0.0))
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = adjust_edge_lengths(
            geom, RemeshOptions(target_edge_length=1e308 * 10.0)
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
