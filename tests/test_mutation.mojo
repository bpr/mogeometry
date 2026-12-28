# ManifoldSurfaceMesh's mutations and compress(), and MeshData.sync across
# them, against geometry-central: tests/data/mutation/reference.txt is
# written by tests/data/mutation/reference.cpp (`pixi run -e ref
# ref-data`), which runs scripts of mutations (after geometry-central's
# test/src/halfedge_mutation_test.cpp) and records each operation's result
# and the mesh's raw arrays after them. The port numbers new elements as
# geometry-central does, so the test replays each script and compares
# everything exactly. tests/data/manager/reference.txt holds scripts of
# geometry-central's MutationManager (with constraints and a policy that
# records each callback; tests/data/manager/reference.cpp), replayed the
# same way. The other tests cover what geometry-central does differently
# or not at all.

from std.collections import Dict
from std.memory import bitcast
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)

from mogeometry import (
    BoundaryLoopData,
    CornerData,
    DEFAULT_RENUMBERING_HISTORY,
    Edge,
    EdgeData,
    Face,
    FaceData,
    Halfedge,
    HalfedgeData,
    MESH_CHECKS,
    ManifoldSurfaceMesh,
    MutationManager,
    MutationPolicy,
    MutationPolicyPair,
    Vector3,
    Vertex,
    VertexData,
    VertexPositionGeometry,
    make_manifold_surface_mesh_and_geometry,
    point_line_segment_nearest_location,
)
from mogeometry.errors import GeometryError

comptime REFERENCE = "tests/data/mutation/reference.txt"
comptime MANAGER_REFERENCE = "tests/data/manager/reference.txt"
comptime EPS = 2.220446049250313e-16


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


struct Step(Copyable, Movable):
    """One line of a script: an operation, or a recorded state or set of
    container labels."""

    var kind: String
    """`op`, `state`, or `labels`."""
    var name: String
    """The operation's name."""
    var args: List[Int]
    var threw: Bool
    """Whether geometry-central threw."""
    var results: List[Int]
    var arrays: Dict[String, List[Int]]
    """A state's or labels' arrays."""

    def __init__(out self, kind: String):
        self.kind = kind
        self.name = String()
        self.args = List[Int]()
        self.threw = False
        self.results = List[Int]()
        self.arrays = Dict[String, List[Int]]()


struct Script(Copyable, Movable):
    var name: String
    var faces: List[List[Int]]
    var steps: List[Step]

    def __init__(out self, name: String):
        self.name = name
        self.faces = List[List[Int]]()
        self.steps = List[Step]()


def _scripts() raises -> List[Script]:
    var out = List[Script]()
    var text: String
    with open(REFERENCE, "r") as f:
        text = f.read()
    var lines = List(text.split("\n"))
    var i = 0
    while i < len(lines):
        var words = List(lines[i].split())
        i += 1
        if len(words) == 0:
            continue
        if words[0] != "script":
            raise Error(t"unexpected line: {lines[i - 1]}")
        var s = Script(String(words[1]))
        var n_faces = atol(List(lines[i].split())[1])
        i += 1
        for _ in range(n_faces):
            var w = List(lines[i].split())
            i += 1
            var face = List[Int]()
            for k in range(1, len(w)):
                face.append(atol(w[k]))
            s.faces.append(face^)
        while True:
            var w = List(lines[i].split())
            i += 1
            if w[0] == "end":
                break
            if w[0] == "op":
                var step = Step("op")
                step.name = String(w[1])
                var k = 2
                while w[k] != "=":
                    step.args.append(atol(w[k]))
                    k += 1
                k += 1
                if k < len(w) and w[k] == "threw":
                    step.threw = True
                else:
                    while k < len(w):
                        step.results.append(atol(w[k]))
                        k += 1
                s.steps.append(step^)
                continue
            # a state or labels block, up to its end line
            var step = Step(String(w[0]))
            var close = "end" + String(w[0])
            while True:
                var a = List(lines[i].split())
                i += 1
                if a[0] == close:
                    break
                var xs = List[Int]()
                for k in range(2, len(a)):
                    xs.append(atol(a[k]))
                if len(xs) != atol(a[1]):
                    raise Error(t"bad array length: {a[0]}")
                step.arrays[String(a[0])] = xs^
            s.steps.append(step^)
        out.append(s^)
    if len(out) == 0:
        raise Error(t"no scripts in {REFERENCE}")
    return out^


# ===----------------------------------------------------------------------=== #
# Replaying a script
# ===----------------------------------------------------------------------=== #


def _run(mut mesh: ManifoldSurfaceMesh, step: Step) raises -> List[Int]:
    """Performs an operation, returning its results as geometry-central's
    driver prints them."""
    var out = List[Int]()
    ref a = step.args
    var op = step.name
    match op:
        case "flip":
            out.append(Int(mesh.flip(Edge(a[0]))))
        case "insert_along":
            out.append(mesh.insert_vertex_along_edge(Edge(a[0])).index())
        case "split":
            out.append(mesh.split_edge_triangular(Edge(a[0])).index())
        case "connect":
            out.append(
                mesh.connect_vertices(Halfedge(a[0]), Halfedge(a[1])).index()
            )
        case "insert_vertex":
            out.append(mesh.insert_vertex(Face(a[0])).index())
        case "collapse":
            out.append(mesh.collapse_edge_triangular(Edge(a[0])).index())
        case "remove_vertex":
            out.append(mesh.remove_vertex(Vertex(a[0])).index())
        case "remove_edge":
            out.append(mesh.remove_edge(Edge(a[0])).index())
        case "remove_face":
            out.append(Int(mesh.remove_face_along_boundary(Face(a[0]))))
        case "triangulate":
            for f in mesh.triangulate(Face(a[0])):
                out.append(f.index())
        case "switch":
            out.append(mesh.switch_halfedge_sides(Edge(a[0])).index())
        case "separate":
            var r = mesh.separate_edge(Edge(a[0]))
            out.append(r.halfedge.index())
            out.append(r.twin.index())
        case "compress":
            mesh.compress()
        case _:
            raise Error(t"unknown operation {op}")
    return out^


def _same(
    context: String, name: String, got: List[Int], want: List[Int]
) raises:
    if len(got) != len(want):
        raise Error(
            t"{context}: {name} has {len(got)} entries, geometry-central's"
            t" {len(want)}"
        )
    for i in range(len(got)):
        if got[i] != want[i]:
            raise Error(
                t"{context}: {name}[{i}] is {got[i]}, geometry-central's is"
                t" {want[i]}"
            )


def _check_state(mesh: ManifoldSurfaceMesh, step: Step, context: String) raises:
    mesh.validate_connectivity()
    _same(
        context,
        "counts",
        [
            mesh.n_vertices(),
            mesh.n_edges(),
            mesh.n_faces(),
            mesh.n_halfedges(),
            mesh.n_interior_halfedges(),
            mesh.n_boundary_loops(),
        ],
        step.arrays["counts"],
    )
    _same(
        context,
        "capacities",
        [
            mesh.n_vertices_capacity(),
            mesh.n_halfedges_capacity(),
            mesh.n_edges_capacity(),
            mesh.n_faces_capacity(),
            mesh.n_boundary_loops_capacity(),
        ],
        step.arrays["capacities"],
    )
    _same(
        context,
        "index_sizes",
        [
            mesh.vertex_index_size(),
            mesh.halfedge_index_size(),
            mesh.edge_index_size(),
            mesh.face_index_size(),
            mesh.boundary_loop_index_size(),
        ],
        step.arrays["index_sizes"],
    )
    _same(
        context,
        "compressed",
        [Int(mesh.is_compressed())],
        step.arrays["compressed"],
    )
    var he_next = List[Int]()
    var he_vertex = List[Int]()
    var he_face = List[Int]()
    for i in range(mesh.halfedge_index_size()):
        var h = mesh.halfedge(i)
        he_next.append(mesh.next(h).index())
        he_vertex.append(mesh.vertex(h).index())
        he_face.append(mesh.face(h).index())
    _same(context, "he_next", he_next, step.arrays["he_next"])
    _same(context, "he_vertex", he_vertex, step.arrays["he_vertex"])
    _same(context, "he_face", he_face, step.arrays["he_face"])
    var v_halfedge = List[Int]()
    for i in range(mesh.vertex_index_size()):
        v_halfedge.append(mesh.halfedge(mesh.vertex(i)).index())
    _same(context, "v_halfedge", v_halfedge, step.arrays["v_halfedge"])
    var f_halfedge = List[Int]()
    for i in range(mesh.face_index_size()):
        f_halfedge.append(mesh.halfedge(mesh.face(i)).index())
    _same(context, "f_halfedge", f_halfedge, step.arrays["f_halfedge"])
    var bl_halfedge = List[Int]()
    for i in range(mesh.boundary_loop_index_size()):
        bl_halfedge.append(mesh.halfedge(mesh.boundary_loop(i)).index())
    _same(context, "bl_halfedge", bl_halfedge, step.arrays["bl_halfedge"])


struct Labels(Movable):
    """Containers holding each element's index when they were made."""

    var v: VertexData[Int]
    var h: HalfedgeData[Int]
    var c: CornerData[Int]
    var e: EdgeData[Int]
    var f: FaceData[Int]

    def __init__(out self, mesh: ManifoldSurfaceMesh):
        self.v = VertexData[Int](mesh, -1)
        self.h = HalfedgeData[Int](mesh, -1)
        self.c = CornerData[Int](mesh, -1)
        self.e = EdgeData[Int](mesh, -1)
        self.f = FaceData[Int](mesh, -1)
        for x in mesh.vertices():
            self.v[x] = x.index()
        for x in mesh.halfedges():
            self.h[x] = x.index()
        for x in mesh.corners():
            self.c[x] = x.index()
        for x in mesh.edges():
            self.e[x] = x.index()
        for x in mesh.faces():
            self.f[x] = x.index()

    def check(
        mut self, mesh: ManifoldSurfaceMesh, step: Step, context: String
    ) raises:
        self.v.sync(mesh)
        self.h.sync(mesh)
        self.c.sync(mesh)
        self.e.sync(mesh)
        self.f.sync(mesh)
        var v = List[Int]()
        for x in mesh.vertices():
            v.append(self.v[x])
        var h = List[Int]()
        for x in mesh.halfedges():
            h.append(self.h[x])
        var c = List[Int]()
        for x in mesh.corners():
            c.append(self.c[x])
        var e = List[Int]()
        for x in mesh.edges():
            e.append(self.e[x])
        var f = List[Int]()
        for x in mesh.faces():
            f.append(self.f[x])
        _same(context, "vertex labels", v, step.arrays["vertex"])
        _same(context, "halfedge labels", h, step.arrays["halfedge"])
        _same(context, "corner labels", c, step.arrays["corner"])
        _same(context, "edge labels", e, step.arrays["edge"])
        _same(context, "face labels", f, step.arrays["face"])
        # synced containers are as long as the mesh's capacity
        assert_equal(len(self.v), mesh.n_vertices_capacity(), context)
        assert_equal(len(self.e), mesh.n_edges_capacity(), context)
        assert_equal(len(self.f), mesh.n_faces_capacity(), context)


def test_scripts_match_geometry_central() raises:
    var n_ops = 0
    var n_states = 0
    var n_between = 0
    for script in _scripts():
        var mesh = ManifoldSurfaceMesh(script.faces)
        var labels = Labels(mesh)
        for k in range(len(script.steps)):
            ref step = script.steps[k]
            var context = String(script.name, " step ", k, " (", step.name, ")")
            if step.kind == "state":
                _check_state(mesh, step, context)
                n_states += 1
            elif step.kind == "labels":
                labels.check(mesh, step, context)
            elif step.name == "label":
                labels = Labels(mesh)
            elif (
                step.name == "separate"
                and step.threw
                and not mesh.is_boundary(Edge(step.args[0]))
            ):
                # geometry-central throws "not implemented" on an edge
                # between two boundary vertices; the port separates it,
                # checked on a copy so that the script can go on
                n_ops += 1
                var e = Edge(step.args[0])
                assert_true(
                    mesh.is_boundary(mesh.first_vertex(e))
                    and mesh.is_boundary(mesh.second_vertex(e)),
                    context,
                )
                var trial = mesh.copy()
                var nv = trial.n_vertices()
                try:
                    _ = trial.separate_edge(e)
                    trial.validate_connectivity()
                except err:
                    raise Error(t"{context}: {err}")
                assert_equal(trial.n_vertices(), nv + 2, context)
                n_between += 1
            else:
                n_ops += 1
                var threw = False
                var got = List[Int]()
                try:
                    got = _run(mesh, step)
                except err:
                    threw = True
                    if not step.threw:
                        raise Error(t"{context}: raised {err}")
                if step.threw and not threw:
                    raise Error(t"{context}: geometry-central threw")
                if not threw:
                    _same(context, "results", got, step.results)
    print(
        "replayed",
        n_ops,
        "operations,",
        n_states,
        "states;",
        n_between,
        "separations between boundary vertices (geometry-central threw)",
    )
    assert_true(n_ops > 9000)


# ===----------------------------------------------------------------------=== #
# Meshes for the tests below
# ===----------------------------------------------------------------------=== #


def _grid(n: Int, m: Int, triangles: Bool) raises -> ManifoldSurfaceMesh:
    """Builds an n x m grid of vertices (as in the reference drivers)."""
    var f = List[List[Int]]()
    for i in range(n - 1):
        for j in range(m - 1):
            var a = i * m + j
            var b = a + 1
            var c = a + m + 1
            var d = a + m
            if not triangles:
                f.append([a, b, c, d])
            elif (i + j) % 2 == 0:
                f.append([a, b, c])
                f.append([a, c, d])
            else:
                f.append([a, b, d])
                f.append([b, c, d])
    return ManifoldSurfaceMesh(f)


def _perforated(n: Int) raises -> ManifoldSurfaceMesh:
    """Builds a triangulated n x n grid with two triangles left out in two
    places: three boundary loops."""
    var f = List[List[Int]]()
    for i in range(n - 1):
        for j in range(n - 1):
            if (i == 1 and j == 1) or (i == n - 3 and j == n - 3):
                continue
            var a = i * n + j
            f.append([a, a + 1, a + n + 1])
            f.append([a, a + n + 1, a + n])
    return ManifoldSurfaceMesh(f)


def _dodecahedron() raises -> ManifoldSurfaceMesh:
    var f: List[List[Int]] = [
        [4, 1, 2, 3, 5],
        [8, 6, 7, 3, 2],
        [12, 9, 10, 11, 13],
        [16, 14, 15, 11, 10],
        [18, 17, 13, 11, 15],
        [17, 18, 5, 3, 7],
        [20, 19, 8, 2, 1],
        [19, 20, 16, 10, 9],
        [19, 9, 12, 6, 8],
        [6, 12, 13, 17, 7],
        [14, 4, 5, 18, 15],
        [4, 14, 16, 20, 1],
    ]
    for ref face in f:
        for ref v in face:
            v -= 1
    return ManifoldSurfaceMesh(f)


def _interior_vertex(mesh: ManifoldSurfaceMesh) raises -> Vertex:
    """Returns an interior vertex of degree more than 3."""
    for v in mesh.vertices():
        if not mesh.is_boundary(v) and mesh.degree(v) > 3:
            return v
    raise Error("no interior vertex of degree > 3")


def _remove_some_vertex(mut mesh: ManifoldSurfaceMesh) raises:
    """Removes the first interior vertex that can be removed."""
    var candidates = List[Vertex]()
    for v in mesh.vertices():
        if not mesh.is_boundary(v):
            candidates.append(v)
    for v in candidates:
        if mesh.remove_vertex(v).is_valid():
            return
    raise Error("no removable vertex")


def _interior_count(mesh: ManifoldSurfaceMesh) -> Int:
    var n = 0
    for h in mesh.halfedges():
        if mesh.is_interior(h):
            n += 1
    return n


# ===----------------------------------------------------------------------=== #
# Containers across mutation and compress()
# ===----------------------------------------------------------------------=== #


def test_container_expand() raises:
    # ContainerExpandTest: values set before the mesh grows are kept, and
    # new elements get the default
    var mesh = _grid(6, 6, True)
    var n_v = mesh.n_vertices()
    var n_h = mesh.n_halfedges()
    var n_e = mesh.n_edges()
    var n_f = mesh.n_faces()
    var v_data = VertexData[Int](mesh, 42)
    var h_data = HalfedgeData[Int](mesh, 42)
    var e_data = EdgeData[Int](mesh, 42)
    var f_data = FaceData[Int](mesh, 42)
    for v in mesh.vertices():
        v_data[v] = 17
    for h in mesh.halfedges():
        h_data[h] = 17
    for e in mesh.edges():
        e_data[e] = 17
    for f in mesh.faces():
        f_data[f] = 17
    for _ in range(2):
        var edges = List[Edge]()
        for e in mesh.edges():
            edges.append(e)
        for e in edges:
            _ = mesh.split_edge_triangular(e)
    mesh.validate_connectivity()
    v_data.sync(mesh)
    h_data.sync(mesh)
    e_data.sync(mesh)
    f_data.sync(mesh)
    var counts: List[Int] = [0, 0, 0, 0]
    for v in mesh.vertices():
        assert_true(v_data[v] == 17 or v_data[v] == 42)
        counts[0] += Int(v_data[v] == 17)
    for h in mesh.halfedges():
        assert_true(h_data[h] == 17 or h_data[h] == 42)
        counts[1] += Int(h_data[h] == 17)
    for e in mesh.edges():
        assert_true(e_data[e] == 17 or e_data[e] == 42)
        counts[2] += Int(e_data[e] == 17)
    for f in mesh.faces():
        assert_true(f_data[f] == 17 or f_data[f] == 42)
        counts[3] += Int(f_data[f] == 17)
    assert_equal(counts[0], n_v)
    assert_equal(counts[1], n_h)
    assert_equal(counts[2], n_e)
    assert_equal(counts[3], n_f)


def test_boundary_loop_data_follows_compress() raises:
    # geometry-central hands its BoundaryLoopData the loops' renumbering
    # backward (compress_faces lists them by face index, which runs opposite
    # to loop index), reversing their values; here each value stays with
    # its loop
    var mesh = _perforated(8)
    assert_equal(mesh.n_boundary_loops(), 3)
    var loop_of = VertexData[Int](mesh, -1)  # each boundary vertex's loop
    var label = BoundaryLoopData[Int](mesh, -1)
    for b in mesh.boundary_loops():
        label[b] = 100 + b.index()
        for v in mesh.adjacent_vertices(b):
            loop_of[v] = b.index()
    # delete something, so compress() renumbers
    var center = mesh.vertex(3 * 8 + 4)
    assert_false(mesh.is_boundary(center))
    assert_true(mesh.remove_vertex(center).is_valid())
    mesh.compress()
    loop_of.sync(mesh)
    label.sync(mesh)
    for b in mesh.boundary_loops():
        for v in mesh.adjacent_vertices(b):
            assert_equal(label[b], 100 + loop_of[v])


def test_sync_through_several_compressions() raises:
    var mesh = _grid(7, 7, True)
    var label = VertexData[Int](mesh, -1)
    for v in mesh.vertices():
        label[v] = v.index()
    var survivors = List[Int]()  # original indices, in order
    for v in mesh.vertices():
        survivors.append(v.index())
    for round in range(3):
        # remove an interior vertex of the current mesh
        var victim = _interior_vertex(mesh)
        var original = survivors[victim.index()]
        _ = mesh.remove_vertex(victim)
        mesh.compress()
        assert_equal(mesh.mesh_generation(), round + 1)
        var kept = List[Int]()
        for x in survivors:
            if x != original:
                kept.append(x)
        survivors = kept^
    # three compressions behind: within the default history
    assert_true(DEFAULT_RENUMBERING_HISTORY >= 3)
    label.sync(mesh)
    assert_equal(len(label), mesh.n_vertices())
    for v in mesh.vertices():
        assert_equal(label[v], survivors[v.index()])


def test_renumbering_history() raises:
    var mesh = _grid(6, 6, True)
    var data = VertexData[Int](mesh, 0)
    mesh.set_renumbering_history(1)
    for _ in range(2):
        _remove_some_vertex(mesh)
        mesh.compress()
    with assert_raises(check=lambda (e: GeometryError): e.kind == .mismatch):
        data.sync(mesh)
    # a container one compression behind still catches up
    var recent = VertexData[Int](mesh, 0)
    _remove_some_vertex(mesh)
    mesh.compress()
    assert_equal(mesh.mesh_generation(), 3)
    recent.sync(mesh)
    assert_equal(len(recent), mesh.n_vertices())
    with assert_raises(check=lambda (e: GeometryError): e.kind == .mismatch):
        _ = mesh.renumbering(0, 1)


def test_sync_rejects_old_copies_and_other_meshes() raises:
    var mesh = _grid(5, 5, True)
    var before = mesh.copy()
    _ = mesh.collapse_edge_triangular(mesh.edge(10))
    mesh.compress()
    var data = VertexData[Int](mesh, 0)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .mismatch):
        data.sync(before)
    var other = _grid(4, 4, True)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .mismatch):
        data.sync(other)


def test_compress_invalidates_handles() raises:
    var mesh = _grid(5, 5, True)
    var v = mesh.vertex(3)
    var e = mesh.edge(20)
    _ = mesh.collapse_edge_triangular(mesh.edge(10))
    # mutation keeps handles
    assert_true(mesh.owns(v))
    var tag = mesh.mesh_tag()
    mesh.compress()
    assert_true(mesh.mesh_tag() != tag)
    if MESH_CHECKS:
        assert_false(mesh.owns(v))
        assert_false(mesh.owns(e))
    assert_true(mesh.owns(mesh.vertex(3)))
    # compressing a compressed mesh changes nothing
    tag = mesh.mesh_tag()
    mesh.compress()
    assert_equal(mesh.mesh_tag(), tag)
    assert_equal(mesh.mesh_generation(), 1)


def test_compress_after_growth_only() raises:
    # nothing deleted: compress() renumbers nothing, but trims capacity
    var mesh = _grid(4, 4, True)
    var data = VertexData[Int](mesh, 5)
    _ = mesh.split_edge_triangular(mesh.edge(0))
    assert_false(mesh.is_compressed())
    assert_true(mesh.n_vertices_capacity() > mesh.n_vertices())
    mesh.compress()
    assert_equal(mesh.n_vertices_capacity(), mesh.n_vertices())
    data.sync(mesh)
    assert_equal(len(data), mesh.n_vertices())
    for v in mesh.vertices():
        assert_equal(data[v], 5)


# ===----------------------------------------------------------------------=== #
# Where the port goes beyond geometry-central
# ===----------------------------------------------------------------------=== #


def test_separate_edge_on_polygons() raises:
    # geometry-central walks the new vertex's halfedges by next(next(h)),
    # which loops forever unless the faces are triangles
    var quads = _grid(5, 5, False)
    var n = 0
    for i in range(quads.n_edges()):
        var e = Edge(i)
        if quads.is_dead(e) or quads.is_boundary(e):
            continue
        var a = quads.is_boundary(quads.first_vertex(e))
        var b = quads.is_boundary(quads.second_vertex(e))
        if a and b:
            continue
        var r = quads.separate_edge(e)
        assert_true(quads.is_interior(r.halfedge))
        assert_true(quads.is_interior(r.twin))
        assert_false(quads.is_interior(quads.twin(r.halfedge)))
        quads.validate_connectivity()
        n += 1
        if n == 4:
            break
    assert_equal(n, 4)
    assert_equal(quads.n_interior_halfedges(), _interior_count(quads))

    var dodecahedron = _dodecahedron()
    var r = dodecahedron.separate_edge(dodecahedron.edge(0))  # a new loop
    dodecahedron.validate_connectivity()
    assert_equal(dodecahedron.n_boundary_loops(), 1)
    assert_equal(dodecahedron.degree(dodecahedron.boundary_loop(0)), 2)
    r = dodecahedron.separate_edge(dodecahedron.edge(1))  # one end on it
    dodecahedron.validate_connectivity()
    assert_equal(dodecahedron.n_boundary_loops(), 1)
    assert_equal(dodecahedron.n_vertices(), 21)
    assert_equal(
        dodecahedron.n_interior_halfedges(), _interior_count(dodecahedron)
    )
    assert_equal(dodecahedron.n_corners(), 60)
    _ = r


def test_separate_edge_errors() raises:
    var mesh = _grid(4, 4, True)
    var boundary = Edge()
    for e in mesh.edges():
        if mesh.is_boundary(e):
            boundary = e
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = mesh.separate_edge(boundary)
    mesh.validate_connectivity()


def _torus_mesh(n: Int, m: Int) raises -> ManifoldSurfaceMesh:
    """A triangulated torus, `n` by `m` vertices."""
    var f = List[List[Int]]()
    for i in range(n):
        for j in range(m):
            var a = i * m + j
            var b = ((i + 1) % n) * m + j
            var c = ((i + 1) % n) * m + (j + 1) % m
            var d = i * m + (j + 1) % m
            f.append([a, b, c])
            f.append([a, c, d])
    return ManifoldSurfaceMesh(f)


def _check_cut(
    mesh: ManifoldSurfaceMesh,
    v: Int,
    e: Int,
    loops: Int,
    components: Int,
    chi: Int,
) raises:
    mesh.validate_connectivity()
    assert_equal(mesh.n_vertices(), v)
    assert_equal(mesh.n_edges(), e)
    assert_equal(mesh.n_boundary_loops(), loops)
    assert_equal(mesh.n_connected_components(), components)
    assert_equal(mesh.euler_characteristic(), chi)
    assert_equal(mesh.n_interior_halfedges(), _interior_count(mesh))


def test_separate_edge_between_boundaries() raises:
    # Both ends on the boundary (geometry-central throws "not implemented"):
    # each end splits in two

    # one loop, the surface split: a grid's corner triangle cut off
    var grid = _grid(4, 4, True)
    var e = grid.connecting_edge(Vertex(2), Vertex(7))
    var nv = grid.n_vertices()
    var ne = grid.n_edges()
    var cut = grid.separate_edge(e)
    _check_cut(grid, nv + 2, ne + 1, 2, 2, 4)  # two disks (loops as faces)
    for h in [cut.halfedge, cut.twin]:
        assert_true(grid.is_interior(h))
        assert_false(grid.is_interior(grid.twin(h)))

    # one loop, the surface not split: a torus cut around its tube, edge
    # by edge (the last edge joins two boundary vertices of one loop)
    var torus = _torus_mesh(6, 5)
    nv = torus.n_vertices()
    ne = torus.n_edges()
    for j in range(5):
        _ = torus.separate_edge(
            torus.connecting_edge(Vertex(j), Vertex((j + 1) % 5))
        )
    _check_cut(torus, nv + 5, ne + 5, 2, 1, 2)  # an annulus

    # two loops joined: an annulus (inner ring 0..5, outer 6..11) cut
    # along a radial edge becomes a disk
    var f = List[List[Int]]()
    for k in range(6):
        var k1 = (k + 1) % 6
        f.append([k, 6 + k, 6 + k1])
        f.append([k, 6 + k1, k1])
    var annulus = ManifoldSurfaceMesh(f)
    nv = annulus.n_vertices()
    ne = annulus.n_edges()
    _ = annulus.separate_edge(annulus.connecting_edge(Vertex(0), Vertex(6)))
    _check_cut(annulus, nv + 2, ne + 1, 1, 1, 2)


def test_remove_face_along_boundary_on_quads() raises:
    # geometry-central fixes only one of the face's other vertices, which
    # is all of them in a triangle
    var mesh = _grid(5, 5, False)
    var n_corners = mesh.n_corners()
    var f = mesh.face(1)  # a quad on the bottom edge, not a corner
    assert_true(mesh.remove_face_along_boundary(f))
    mesh.validate_connectivity()
    assert_equal(mesh.n_faces(), 15)
    assert_equal(mesh.n_corners(), n_corners - 4)
    assert_equal(mesh.n_interior_halfedges(), _interior_count(mesh))
    # a corner quad has two boundary edges: not supported
    assert_false(mesh.remove_face_along_boundary(mesh.face(0)))
    # an interior face
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = mesh.remove_face_along_boundary(mesh.face(6))
    # one boundary edge, but vertex 6 is on the new hole: an hourglass
    assert_false(mesh.remove_face_along_boundary(mesh.face(4)))
    # beside the hole, its far vertices interior
    assert_true(mesh.remove_face_along_boundary(mesh.face(5)))
    mesh.validate_connectivity()
    assert_equal(mesh.n_interior_halfedges(), _interior_count(mesh))


def test_mutation_errors() raises:
    var quads = _grid(4, 4, False)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = quads.split_edge_triangular(quads.edge(4))
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = quads.collapse_edge_triangular(quads.edge(4))
    var bl = quads.as_face(quads.boundary_loop(0))
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = quads.triangulate(bl)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = quads.insert_vertex(bl)
    var h = quads.halfedge(bl)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = quads.connect_vertices(h, quads.next(quads.next(h)))
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = quads.remove_edge(quads.edge(0))  # on the boundary
    var corner = quads.vertex(0)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = quads.remove_vertex(corner)
    quads.validate_connectivity()
    assert_true(quads.is_compressed())


def test_collapse_at_an_ear() raises:
    # In a 4 x 4 triangulated grid, corner 3 is an ear (one triangle, 2 3
    # 7). Collapsing boundary edge 3 7, whose interior halfedge leaves the
    # ear, removes the ear: 7 survives, 2 stays, and 2 7 becomes a boundary
    # edge (geometry-central removes vertex 2 instead, leaving 3 in its
    # place)
    var mesh = _grid(4, 4, True)
    var e = Edge()
    for h in mesh.outgoing_halfedges(Vertex(3)):
        if mesh.is_interior(h) and mesh.tip_vertex(h) == Vertex(7):
            e = mesh.edge(h)
    assert_true(e != Edge())
    var nv = mesh.n_vertices()
    var ne = mesh.n_edges()
    var nf = mesh.n_faces()
    var v = mesh.collapse_edge_triangular(e)
    assert_equal(v, Vertex(7))
    assert_true(mesh.is_dead(Vertex(3)))
    assert_false(mesh.is_dead(Vertex(2)))
    assert_equal(mesh.n_vertices(), nv - 1)
    assert_equal(mesh.n_edges(), ne - 2)
    assert_equal(mesh.n_faces(), nf - 1)
    assert_equal(mesh.n_interior_halfedges(), _interior_count(mesh))
    var e27 = mesh.connecting_edge(Vertex(2), Vertex(7))
    assert_true(mesh.is_boundary(e27))
    assert_true(mesh.is_boundary(Vertex(2)) and mesh.is_boundary(Vertex(7)))
    assert_equal(mesh.n_boundary_loops(), 1)
    var loop_length = 0
    for _ in mesh.adjacent_halfedges(mesh.boundary_loop(0)):
        loop_length += 1
    assert_equal(loop_length, 11)
    mesh.validate_connectivity()

    # Through a manager, the survivor takes the position and the triangle's
    # third vertex keeps its own
    var ps = List[Vector3]()
    for i in range(4):
        for j in range(4):
            ps.append(Vector3(Float64(i), Float64(j), 0))
    var grid = _grid(4, 4, True)
    var geom = make_manifold_surface_mesh_and_geometry(
        grid.get_face_vertex_list(), ps
    )
    var e37 = geom.mesh().connecting_edge(Vertex(3), Vertex(7))
    var mm = MutationManager()
    var w = mm.collapse_edge(geom, e37, Vector3(0.5, 2.5, 0))
    assert_equal(w, Vertex(7))
    assert_true(geom.vertex_positions_mut()[Vertex(7)] == Vector3(0.5, 2.5, 0))
    assert_true(geom.vertex_positions_mut()[Vertex(2)] == Vector3(0, 2, 0))


def test_flip_refusals() raises:
    var mesh = _grid(4, 4, True)
    for e in mesh.edges():
        if mesh.is_boundary(e):
            assert_false(mesh.flip(e))
            break
    var quads = _grid(3, 3, False)
    for e in quads.edges():
        assert_false(quads.flip(e))
    # flipping twice restores the connectivity (not the halfedge choices)
    var faces_before = mesh.get_face_vertex_list()
    var interior = Edge()
    for e in mesh.edges():
        if not mesh.is_boundary(e):
            interior = e
            break
    var ends = mesh.adjacent_vertices(interior)
    assert_true(mesh.flip(interior))
    var after = mesh.adjacent_vertices(interior)
    assert_true(after.first != ends.first and after.first != ends.second)
    assert_true(mesh.flip(interior))
    var restored = mesh.adjacent_vertices(interior)
    assert_true(
        (restored.first == ends.first and restored.second == ends.second)
        or (restored.first == ends.second and restored.second == ends.first)
    )
    assert_equal(len(mesh.get_face_vertex_list()), len(faces_before))
    mesh.validate_connectivity()


def test_triangulate_and_compress_round_trip() raises:
    var mesh = _dodecahedron()
    var faces = List[Face]()
    for f in mesh.faces():
        faces.append(f)
    for f in faces:
        var tris = mesh.triangulate(f)
        assert_equal(len(tris), 3)
        assert_true(tris[0] == f)
    assert_true(mesh.is_triangular())
    assert_equal(mesh.n_faces(), 36)
    assert_equal(mesh.euler_characteristic(), 2)
    mesh.compress()
    var rebuilt = ManifoldSurfaceMesh(mesh.get_face_vertex_list())
    assert_equal(rebuilt.n_edges(), mesh.n_edges())
    rebuilt.validate_connectivity()


# ===----------------------------------------------------------------------=== #
# MutationManager against geometry-central
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct Event(Copyable, Movable):
    """A callback (or an operation): its name, its integer arguments
    (element indices), and its floating-point ones."""

    var name: String
    var ints: List[Int]
    var doubles: List[Float64]


struct Recorder(MutationPolicy):
    """A policy that records every callback, as the driver's does."""

    var events: List[Event]

    def __init__(out self):
        self.events = List[Event]()

    def before_vertex_reposition(
        mut self, mesh: ManifoldSurfaceMesh, v: Vertex, offset: Vector3
    ) raises:
        self.events.append(
            Event(
                "before_reposition", [v.index()], [offset.x, offset.y, offset.z]
            )
        )

    def before_edge_flip(mut self, mesh: ManifoldSurfaceMesh, e: Edge) raises:
        self.events.append(Event("before_flip", [e.index()], []))

    def after_edge_flip(mut self, mesh: ManifoldSurfaceMesh, e: Edge) raises:
        self.events.append(Event("after_flip", [e.index()], []))

    def before_edge_split(
        mut self, mesh: ManifoldSurfaceMesh, e: Edge, t: Float64
    ) raises:
        self.events.append(Event("before_split", [e.index()], [t]))

    def after_edge_split(
        mut self,
        mesh: ManifoldSurfaceMesh,
        he1: Halfedge,
        he2: Halfedge,
        t: Float64,
    ) raises:
        self.events.append(
            Event("after_split", [he1.index(), he2.index()], [t])
        )

    def before_edge_collapse(
        mut self, mesh: ManifoldSurfaceMesh, e: Edge, t: Float64
    ) raises:
        self.events.append(Event("before_collapse", [e.index()], [t]))

    def after_edge_collapse(
        mut self, mesh: ManifoldSurfaceMesh, v: Vertex, t: Float64
    ) raises:
        self.events.append(Event("after_collapse", [v.index()], [t]))

    def before_face_split(
        mut self, mesh: ManifoldSurfaceMesh, f: Face, bary: List[Float64]
    ) raises:
        self.events.append(Event("before_face_split", [f.index()], bary.copy()))

    def after_face_split(
        mut self, mesh: ManifoldSurfaceMesh, v: Vertex, bary: List[Float64]
    ) raises:
        self.events.append(Event("after_face_split", [v.index()], bary.copy()))


struct ManagerOp(Copyable, Movable):
    var op: Event
    var events: List[Event]
    """The callbacks the operation made."""
    var result: Int
    var threw: Bool

    def __init__(out self, var op: Event, var events: List[Event]):
        self.op = op^
        self.events = events^
        self.result = 0
        self.threw = False


struct ManagerScript(Copyable, Movable):
    var name: String
    var geometry: Bool
    var faces: List[List[Int]]
    var positions: List[Vector3]
    var ops: List[ManagerOp]
    var state: Step
    var moved: List[Int]
    var constraints: Dict[String, List[Int]]

    def __init__(out self, name: String, geometry: Bool):
        self.name = name
        self.geometry = geometry
        self.faces = List[List[Int]]()
        self.positions = List[Vector3]()
        self.ops = List[ManagerOp]()
        self.state = Step("state")
        self.moved = List[Int]()
        self.constraints = Dict[String, List[Int]]()


def _float(word: StringSpan) raises -> Float64:
    return bitcast[.float64](Int64(atol(word)))


def _event(words: List[StringSpan[_]]) raises -> Event:
    """Parses `KIND NAME INTS... ; DOUBLES...` (up to an `=` if there is
    one)."""
    var e = Event(String(words[1]), List[Int](), List[Float64]())
    var k = 2
    while words[k] != ";":
        e.ints.append(atol(words[k]))
        k += 1
    k += 1
    while k < len(words) and words[k] != "=":
        e.doubles.append(_float(words[k]))
        k += 1
    return e^


def _manager_scripts() raises -> List[ManagerScript]:
    var out = List[ManagerScript]()
    var text: String
    with open(MANAGER_REFERENCE, "r") as f:
        text = f.read()
    var lines = List(text.split("\n"))
    var i = 0
    while i < len(lines):
        var words = List(lines[i].split())
        i += 1
        if len(words) == 0:
            continue
        if words[0] != "script":
            raise Error(t"unexpected line: {lines[i - 1]}")
        var s = ManagerScript(String(words[1]), words[2] == "geometry")
        var n_faces = atol(List(lines[i].split())[1])
        i += 1
        for _ in range(n_faces):
            var w = List(lines[i].split())
            i += 1
            var face = List[Int]()
            for k in range(1, len(w)):
                face.append(atol(w[k]))
            s.faces.append(face^)
        var pending = List[Event]()
        while True:
            var w = List(lines[i].split())
            i += 1
            if w[0] == "end":
                break
            match w[0]:
                case "positions":
                    for k in range(2, len(w), 3):
                        s.positions.append(
                            Vector3(
                                _float(w[k]), _float(w[k + 1]), _float(w[k + 2])
                            )
                        )
                case "ev":
                    pending.append(_event(w))
                case "op":
                    var op = ManagerOp(_event(w), pending^)
                    pending = List[Event]()
                    if w[len(w) - 1] == "threw":
                        op.threw = True
                    else:
                        op.result = atol(w[len(w) - 1])
                    s.ops.append(op^)
                case "state":
                    while True:
                        var a = List(lines[i].split())
                        i += 1
                        if a[0] == "endstate":
                            break
                        var xs = List[Int]()
                        for k in range(2, len(a)):
                            xs.append(atol(a[k]))
                        s.state.arrays[String(a[0])] = xs^
                case "moved":
                    for k in range(2, len(w)):
                        s.moved.append(atol(w[k]))
                case "constraint":
                    var xs = List[Int]()
                    for k in range(3, len(w)):
                        xs.append(atol(w[k]))
                    s.constraints[String(w[1])] = xs^
                case _:
                    raise Error(t"unexpected line: {lines[i - 1]}")
        out.append(s^)
    if len(out) == 0:
        raise Error(t"no scripts in {MANAGER_REFERENCE}")
    return out^


def _set_constraints[
    PolicyType: MutationPolicy
](mut mm: MutationManager[PolicyType], mesh: ManifoldSurfaceMesh):
    """Sets the driver's constraints, by element index on the starting
    mesh."""
    var rep = VertexData[Bool](mesh, True)
    for v in mesh.vertices():
        rep[v] = v.index() % 9 != 4
    mm.set_repositionable_vertices(rep^, True)
    var split = EdgeData[Bool](mesh, True)
    var collapse = EdgeData[Bool](mesh, True)
    var flip = EdgeData[Bool](mesh, True)
    for e in mesh.edges():
        split[e] = e.index() % 7 != 3
        collapse[e] = e.index() % 5 != 1
        flip[e] = e.index() % 6 != 2
    mm.set_splittable_edges(split^, True)
    mm.set_collapsible_edges(collapse^, False)
    mm.set_flippable_edges(flip^, True)
    var face_split = FaceData[Bool](mesh, True)
    for f in mesh.faces():
        face_split[f] = f.index() % 8 != 5
    mm.set_splittable_faces(face_split^, True)


def _index(h: Halfedge) -> Int:
    return -1 if h == Halfedge() else h.index()


def _index(v: Vertex) -> Int:
    return -1 if v == Vertex() else v.index()


def _vec(d: List[Float64], k: Int) -> Vector3:
    return Vector3(d[k], d[k + 1], d[k + 2])


def _run_manager_op(
    mut mm: MutationManager[Recorder],
    mut geom: VertexPositionGeometry,
    op: Event,
) raises -> Int:
    var i = op.ints[0]
    ref d = op.doubles
    if op.name == "split_t":
        return _index(mm.split_edge(geom, geom.mesh().edge(i), d[0]))
    if op.name == "split_p":
        return _index(mm.split_edge(geom, geom.mesh().edge(i), _vec(d, 0)))
    if op.name == "split_tp":
        return _index(
            mm.split_edge(geom, geom.mesh().edge(i), d[0], _vec(d, 1))
        )
    if op.name == "flip":
        return Int(mm.flip_edge(geom, geom.mesh().edge(i)))
    if op.name == "collapse_t":
        return _index(mm.collapse_edge(geom, geom.mesh().edge(i), d[0]))
    if op.name == "collapse_p":
        return _index(mm.collapse_edge(geom, geom.mesh().edge(i), _vec(d, 0)))
    if op.name == "split_face":
        return _index(mm.split_face(geom, geom.mesh().face(i), d))
    if op.name == "reposition":
        return Int(
            mm.reposition_vertex(geom, geom.mesh().vertex(i), _vec(d, 0))
        )
    raise Error(t"unknown op {op.name}")


def _run_manager_op(
    mut mm: MutationManager[Recorder],
    mut mesh: ManifoldSurfaceMesh,
    op: Event,
) raises -> Int:
    var i = op.ints[0]
    ref d = op.doubles
    if op.name == "split_t":
        return _index(mm.split_edge(mesh, mesh.edge(i), d[0]))
    if op.name == "flip":
        return Int(mm.flip_edge(mesh, mesh.edge(i)))
    if op.name == "collapse_t":
        return _index(mm.collapse_edge(mesh, mesh.edge(i), d[0]))
    if op.name == "split_face":
        return _index(mm.split_face(mesh, mesh.face(i), d))
    raise Error(t"unknown op {op.name}")


def _close(got: Float64, want: Float64) -> Bool:
    """Returns whether two values are within 16 roundoffs (the port fuses
    multiply-adds the reference does not)."""
    return abs(got - want) <= 16.0 * EPS * max(1.0, abs(want))


def _same_events(
    context: String,
    got: List[Event],
    want: List[Event],
) raises:
    if len(got) != len(want):
        raise Error(
            t"{context}: {len(got)} callbacks, geometry-central's {len(want)}"
        )
    for k in range(len(got)):
        ref g = got[k]
        ref w = want[k]
        var at = String(context, " callback ", k, " (", w.name, ")")
        assert_equal(g.name, w.name, at)
        _same(at, "indices", g.ints, w.ints)
        assert_equal(len(g.doubles), len(w.doubles), at)
        for j in range(len(g.doubles)):
            if w.name == "before_collapse" and w.doubles[j] == -1.0:
                # geometry-central's collapse_edge(e, position) shadows its
                # t_collapse, so its policies get -1; the port's get the
                # parameter of the nearest point
                assert_true(0.0 <= g.doubles[j] <= 1.0, at)
                continue
            if w.name == "after_collapse" and w.doubles[j] == -1.0:
                assert_true(0.0 <= g.doubles[j] <= 1.0, at)
                continue
            assert_true(
                _close(g.doubles[j], w.doubles[j]),
                String(t"{at}: {g.doubles[j]} vs {w.doubles[j]}"),
            )


def _check_manager_end(
    mut mm: MutationManager[Recorder],
    m: ManifoldSurfaceMesh,
    script: ManagerScript,
) raises:
    """Compares the mesh's raw arrays and the constraints at the end of a
    script."""
    _check_state(m, script.state, script.name)
    mm.sync(m)
    var rep = List[Int]()
    for v in m.vertices():
        rep.append(Int(mm.repositionable_vertices.value()[v]))
    var split = List[Int]()
    var collapse = List[Int]()
    var flip = List[Int]()
    for e in m.edges():
        split.append(Int(mm.splittable_edges.value()[e]))
        collapse.append(Int(mm.collapsible_edges.value()[e]))
        flip.append(Int(mm.flippable_edges.value()[e]))
    var face_split = List[Int]()
    for f in m.faces():
        face_split.append(Int(mm.splittable_faces.value()[f]))
    _same(
        script.name,
        "repositionable",
        rep,
        script.constraints["repositionable_vertices"],
    )
    _same(
        script.name, "splittable", split, script.constraints["splittable_edges"]
    )
    _same(
        script.name,
        "collapsible",
        collapse,
        script.constraints["collapsible_edges"],
    )
    _same(script.name, "flippable", flip, script.constraints["flippable_edges"])
    _same(
        script.name,
        "splittable faces",
        face_split,
        script.constraints["splittable_faces"],
    )


def test_manager_scripts_match_geometry_central() raises:
    """Every MutationManager operation of the driver's scripts gives
    geometry-central's result and callbacks (indices exactly, parameters
    and positions within 16 roundoffs), and the mesh, the positions, and
    the constraints (split edges passing theirs to their halves, new
    elements taking the default) end up as geometry-central's."""
    var n_ops = 0
    var n_collapse_p = 0
    for script in _manager_scripts():
        var mm = MutationManager(Recorder())
        var geom = Optional[VertexPositionGeometry]()
        var mesh = ManifoldSurfaceMesh(script.faces)
        if script.geometry:
            var built = make_manifold_surface_mesh_and_geometry(
                script.faces, script.positions
            )
            _set_constraints(mm, built.mesh())
            geom = built^
        else:
            _set_constraints(mm, mesh)
        for k in range(len(script.ops)):
            ref op = script.ops[k]
            var context = String(script.name, " op ", k, " (", op.op.name, ")")
            mm.policy.events.clear()
            var got = 0
            var threw = False
            try:
                if case .some(ref g) = geom:
                    got = _run_manager_op(mm, g, op.op)
                else:
                    got = _run_manager_op(mm, mesh, op.op)
            except err:
                threw = True
                if not op.threw:
                    raise Error(t"{context}: raised {err}")
            if op.threw and not threw:
                raise Error(t"{context}: geometry-central threw")
            if not threw:
                assert_equal(got, op.result, context)
            _same_events(context, mm.policy.events, op.events)
            if op.op.name == "collapse_p" and len(op.events) > 0:
                n_collapse_p += 1
            n_ops += 1

        if case .some(ref g) = geom:
            _check_manager_end(mm, g.mesh(), script)
        else:
            _check_manager_end(mm, mesh, script)
        if case .some(ref g) = geom:
            var k = 0
            for v in g.mesh().vertices():
                assert_equal(v.index(), script.moved[k], script.name)
                var p = g.vertex_positions()[v]
                for j in range(3):
                    var want = bitcast[.float64](Int64(script.moved[k + 1 + j]))
                    assert_true(
                        _close(p[j], want),
                        String(
                            t"{script.name} vertex {v.index()}: {p} coordinate"
                            t" {j}"
                        ),
                    )
                k += 4
            assert_equal(k, len(script.moved))
    print("replayed", n_ops, "manager operations")
    assert_true(n_ops == 640)
    assert_true(n_collapse_p > 20)


# ===----------------------------------------------------------------------=== #
# MutationManager: what the reference data does not cover
# ===----------------------------------------------------------------------=== #


def _wavy_geometry(n: Int, m: Int) raises -> VertexPositionGeometry:
    """Builds a triangulated `n x m` grid with positions off the plane."""
    var mesh = _grid(n, m, True)
    var ps = List[Vector3]()
    for i in range(n):
        for j in range(m):
            var x = Float64(i) + 0.1 * Float64(j % 3)
            var y = Float64(j) + 0.05 * Float64(i % 2)
            ps.append(Vector3(x, y, 0.1 * x * y))
    return make_manifold_surface_mesh_and_geometry(
        mesh.get_face_vertex_list(), ps
    )


struct Names(MutationPolicy):
    """Records callback names with a tag, to see the order of a pair."""

    var tag: String
    var log: List[String]

    def __init__(out self, tag: String):
        self.tag = tag
        self.log = List[String]()

    def before_edge_split(
        mut self, mesh: ManifoldSurfaceMesh, e: Edge, t: Float64
    ) raises:
        self.log.append(self.tag + " before")

    def after_edge_split(
        mut self,
        mesh: ManifoldSurfaceMesh,
        he1: Halfedge,
        he2: Halfedge,
        t: Float64,
    ) raises:
        self.log.append(self.tag + " after")


def test_manager_policies() raises:
    """A manager without a policy works; a pair calls its first policy,
    then its second, before and after."""
    var geom = _wavy_geometry(4, 4)
    var plain = MutationManager()
    var he = plain.split_edge(geom, geom.mesh().edge(0), 0.5)
    assert_true(he != Halfedge())
    var mm = MutationManager(MutationPolicyPair(Names("a"), Names("b")))
    _ = mm.split_edge(geom, geom.mesh().edge(1), 0.5)
    assert_equal(len(mm.policy.first.log), 2)
    assert_equal(mm.policy.first.log[0], "a before")
    assert_equal(mm.policy.second.log[1], "b after")
    geom.mesh().validate_connectivity()


struct Interpolate(MutationPolicy):
    """Keeps a value per vertex through edge splits and collapses, by
    linear interpolation (geometry-central's commented-out
    `manage_pointwise_scalar_data`); a collapse's ends are handed from
    `before` to `after` in the policy's fields."""

    var values: VertexData[Float64]
    var ends: Tuple[Float64, Float64]

    def __init__(out self, var values: VertexData[Float64]):
        self.values = values^
        self.ends = (0.0, 0.0)

    def after_edge_split(
        mut self,
        mesh: ManifoldSurfaceMesh,
        he1: Halfedge,
        he2: Halfedge,
        t: Float64,
    ) raises:
        self.values.sync(mesh)
        var a = self.values[mesh.tip_vertex(he2)]
        var b = self.values[mesh.tip_vertex(he1)]
        self.values[mesh.vertex(he1)] = (1.0 - t) * a + t * b

    def before_edge_collapse(
        mut self, mesh: ManifoldSurfaceMesh, e: Edge, t: Float64
    ) raises:
        var he = mesh.halfedge(e)
        self.ends = (
            self.values[mesh.tail_vertex(he)],
            self.values[mesh.tip_vertex(he)],
        )

    def after_edge_collapse(
        mut self, mesh: ManifoldSurfaceMesh, v: Vertex, t: Float64
    ) raises:
        self.values[v] = (1.0 - t) * self.ends[0] + t * self.ends[1]


def test_manager_policy_tracks_data() raises:
    """A policy keeps a vertex function (the x coordinate) up to date
    through splits and collapses at parameters, which place new vertices
    by the same interpolation: it stays the x coordinate everywhere."""
    var geom = _wavy_geometry(6, 5)
    var x = VertexData[Float64](geom.mesh(), 0.0)
    for v in geom.mesh().vertices():
        x[v] = geom.vertex_positions()[v].x
    var mm = MutationManager(Interpolate(x^))
    var done = 0
    for k in range(40):
        var es = List[Edge]()
        for e in geom.mesh().edges():
            es.append(e)
        var e = es[(37 * k + 11) % len(es)]
        var t = 0.1 + 0.02 * Float64(k % 30)
        if k % 3 == 2:
            if mm.collapse_edge(geom, e, t) != Vertex():
                done += 1
        elif mm.split_edge(geom, e, t) != Halfedge():
            done += 1
    assert_true(done > 30, String(done))
    for v in geom.mesh().vertices():
        var want = geom.vertex_positions()[v].x
        assert_true(abs(mm.policy.values[v] - want) < 1e-12, String(v.index()))


def test_manager_constraints() raises:
    """Refused mutations change nothing and call no policy; a vertex that
    may not move keeps its edges from collapsing; `clear_*` lifts a
    constraint; past a container's end (elements added behind the
    manager's back) the default applies."""
    var geom = _wavy_geometry(4, 4)
    var mm = MutationManager(Recorder())
    var e0 = geom.mesh().edge(0)
    var split = EdgeData[Bool](geom.mesh(), True)
    split[e0] = False
    mm.set_splittable_edges(split^, False)
    var tick = geom.mesh().modification_tick()
    assert_true(mm.split_edge(geom, e0, 0.5) == Halfedge())
    assert_true(mm.split_edge(geom, e0, Vector3(0, 0, 0)) == Halfedge())
    assert_equal(len(mm.policy.events), 0)
    assert_equal(geom.mesh().modification_tick(), tick)

    var he = geom.mesh().halfedge(geom.mesh().edge(5))
    var fixed = VertexData[Bool](geom.mesh(), True)
    fixed[geom.mesh().tail_vertex(he)] = False
    mm.set_repositionable_vertices(fixed^)
    assert_false(mm.may_collapse_edge(geom.mesh(), geom.mesh().edge(5)))
    assert_true(mm.collapse_edge(geom, geom.mesh().edge(5), 0.5) == Vertex())
    assert_false(
        mm.reposition_vertex(
            geom, geom.mesh().tail_vertex(he), Vector3(1, 0, 0)
        )
    )
    mm.clear_repositionable_vertices()
    assert_true(mm.may_collapse_edge(geom.mesh(), geom.mesh().edge(5)))
    mm.clear_splittable_edges()
    assert_true(mm.may_split_edge(e0))

    var faces = FaceData[Bool](geom.mesh(), True)
    var old_size = len(faces)
    mm.set_splittable_faces(faces^, False)
    var center = geom.mesh_mut().insert_vertex(geom.mesh().face(0))
    var newest = Face()
    for f in geom.mesh().adjacent_faces(center):  # not synced
        if newest == Face() or f.index() > newest.index():
            newest = f
    assert_true(newest.index() >= old_size)  # past the container's end
    assert_false(mm.may_split_face(newest))
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = mm.split_face(geom, geom.mesh().face(1), [0.5, 0.5])


struct _Refuse(MutationPolicy):
    """A policy that raises before every edge split."""

    def __init__(out self):
        pass

    def before_edge_split(
        mut self, mesh: ManifoldSurfaceMesh, e: Edge, t: Float64
    ) raises:
        raise Error("not this one")


def test_manager_policy_raises() raises:
    """What a policy raises comes back as an `external` error."""
    var geom = _wavy_geometry(5, 5)
    var mm = MutationManager(_Refuse())
    var n = geom.mesh().n_vertices()
    var e = geom.mesh().edge(12)
    with assert_raises(
        check=lambda (e: GeometryError): e.kind == .external
        and e.message == "not this one"
    ):
        _ = mm.split_edge(geom, e, 0.5)
    assert_equal(geom.mesh().n_vertices(), n)


def test_manager_collapse_parameter() raises:
    """`collapse_edge(geom, e, position)` tells the policy the parameter
    of the point of `e` nearest `position` (geometry-central's always
    says -1) and puts the vertex at `position`."""
    var geom = _wavy_geometry(5, 5)
    var mm = MutationManager(Recorder())
    var e = geom.mesh().edge(12)
    var he = geom.mesh().halfedge(e)
    var a = geom.vertex_positions()[geom.mesh().tail_vertex(he)]
    var b = geom.vertex_positions()[geom.mesh().tip_vertex(he)]
    var p = 0.25 * a + 0.75 * b + Vector3(0.0, 0.0, 0.01)
    var v = mm.collapse_edge(geom, e, p)
    assert_true(v != Vertex())
    var t = point_line_segment_nearest_location(p, a, b)
    assert_true(abs(t - 0.75) < 1e-3)
    assert_equal(mm.policy.events[0].doubles[0], t)
    assert_equal(mm.policy.events[1].doubles[0], t)
    assert_true(geom.vertex_positions()[v] == p)


def test_manager_flip_labels_as_geometry_central() raises:
    """The manager flips three times, as geometry-central does: the edge
    ends between the same vertices as after one flip, but with its
    halfedge reversed, so the meshes are labeled differently."""
    var mesh = _grid(4, 4, True)
    var once = mesh.copy()
    var mm = MutationManager()
    var e = mesh.edge(7)
    assert_true(once.flip(e))
    assert_true(mm.flip_edge(mesh, e))
    var h1 = once.halfedge(e)
    var h3 = mesh.halfedge(e)
    assert_equal(mesh.tail_vertex(h3), once.tip_vertex(h1))
    assert_equal(mesh.tip_vertex(h3), once.tail_vertex(h1))
    mesh.validate_connectivity()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
