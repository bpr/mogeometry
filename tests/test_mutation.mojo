# ManifoldSurfaceMesh's mutations and compress(), and MeshData.sync across
# them, against geometry-central: tests/data/mutation/reference.txt is
# written by tests/data/mutation/reference.cpp (`pixi run -e ref
# ref-data`), which runs scripts of mutations (after geometry-central's
# test/src/halfedge_mutation_test.cpp) and records each operation's result
# and the mesh's raw arrays after them. The port numbers new elements as
# geometry-central does, so the test replays each script and compares
# everything exactly. The other tests cover what geometry-central does
# differently or not at all.

from std.collections import Dict, Set
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)

from mogeometry import (
    DEFAULT_RENUMBERING_HISTORY,
    MESH_CHECKS,
    BoundaryLoop,
    BoundaryLoopData,
    CornerData,
    Edge,
    EdgeData,
    Face,
    FaceData,
    Halfedge,
    HalfedgeData,
    ManifoldSurfaceMesh,
    Vertex,
    VertexData,
)

comptime REFERENCE = "tests/data/mutation/reference.txt"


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
    var lines = text.split("\n")
    var i = 0
    while i < len(lines):
        var words = lines[i].split()
        i += 1
        if len(words) == 0:
            continue
        if words[0] != "script":
            raise Error("unexpected line: " + String(lines[i - 1]))
        var s = Script(String(words[1]))
        var n_faces = atol(lines[i].split()[1])
        i += 1
        for _ in range(n_faces):
            var w = lines[i].split()
            i += 1
            var face = List[Int]()
            for k in range(1, len(w)):
                face.append(atol(w[k]))
            s.faces.append(face^)
        while True:
            var w = lines[i].split()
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
                var a = lines[i].split()
                i += 1
                if a[0] == close:
                    break
                var xs = List[Int]()
                for k in range(2, len(a)):
                    xs.append(atol(a[k]))
                if len(xs) != atol(a[1]):
                    raise Error("bad array length: " + String(a[0]))
                step.arrays[String(a[0])] = xs^
            s.steps.append(step^)
        out.append(s^)
    if len(out) == 0:
        raise Error("no scripts in " + REFERENCE)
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
    if op == "flip":
        out.append(Int(mesh.flip(Edge(a[0]))))
    elif op == "insert_along":
        out.append(mesh.insert_vertex_along_edge(Edge(a[0])).index())
    elif op == "split":
        out.append(mesh.split_edge_triangular(Edge(a[0])).index())
    elif op == "connect":
        out.append(
            mesh.connect_vertices(Halfedge(a[0]), Halfedge(a[1])).index()
        )
    elif op == "insert_vertex":
        out.append(mesh.insert_vertex(Face(a[0])).index())
    elif op == "collapse":
        out.append(mesh.collapse_edge_triangular(Edge(a[0])).index())
    elif op == "remove_vertex":
        out.append(mesh.remove_vertex(Vertex(a[0])).index())
    elif op == "remove_edge":
        out.append(mesh.remove_edge(Edge(a[0])).index())
    elif op == "remove_face":
        out.append(Int(mesh.remove_face_along_boundary(Face(a[0]))))
    elif op == "triangulate":
        for f in mesh.triangulate(Face(a[0])):
            out.append(f.index())
    elif op == "switch":
        out.append(mesh.switch_halfedge_sides(Edge(a[0])).index())
    elif op == "separate":
        var r = mesh.separate_edge(Edge(a[0]))
        out.append(r.halfedge.index())
        out.append(r.twin.index())
    elif op == "compress":
        mesh.compress()
    else:
        raise Error("unknown operation " + op)
    return out^


def _same(
    context: String, name: String, got: List[Int], want: List[Int]
) raises:
    if len(got) != len(want):
        raise Error(
            String(
                context,
                ": ",
                name,
                " has ",
                len(got),
                " entries, geometry-central's ",
                len(want),
            )
        )
    for i in range(len(got)):
        if got[i] != want[i]:
            raise Error(
                String(
                    context,
                    ": ",
                    name,
                    "[",
                    i,
                    "] is ",
                    got[i],
                    ", geometry-central's is ",
                    want[i],
                )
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
            else:
                n_ops += 1
                var threw = False
                var got = List[Int]()
                try:
                    got = _run(mesh, step)
                except err:
                    threw = True
                    if not step.threw:
                        raise Error(String(context, ": raised ", err))
                if step.threw and not threw:
                    raise Error(context + ": geometry-central threw")
                if not threw:
                    _same(context, "results", got, step.results)
    print("replayed", n_ops, "operations,", n_states, "states")
    assert_true(n_ops > 9000)


# ===----------------------------------------------------------------------=== #
# Meshes for the tests below
# ===----------------------------------------------------------------------=== #


def _grid(n: Int, m: Int, triangles: Bool) raises -> ManifoldSurfaceMesh:
    """An n x m grid of vertices (as in the reference drivers)."""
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
    """A triangulated n x n grid with two triangles left out in two places:
    three boundary loops."""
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
    """An interior vertex of degree more than 3."""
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
    # backward (compressFaces lists them by face index, which runs opposite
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
    with assert_raises(contains="no renumbering for generation 1"):
        data.sync(mesh)
    # a container one compression behind still catches up
    var recent = VertexData[Int](mesh, 0)
    _remove_some_vertex(mesh)
    mesh.compress()
    assert_equal(mesh.mesh_generation(), 3)
    recent.sync(mesh)
    assert_equal(len(recent), mesh.n_vertices())
    with assert_raises(contains="no renumbering"):
        _ = mesh.renumbering(0, 1)


def test_sync_rejects_old_copies_and_other_meshes() raises:
    var mesh = _grid(5, 5, True)
    var before = mesh.copy()
    _ = mesh.collapse_edge_triangular(mesh.edge(10))
    mesh.compress()
    var data = VertexData[Int](mesh, 0)
    with assert_raises(contains="a copy from before a compress"):
        data.sync(before)
    var other = _grid(4, 4, True)
    with assert_raises(contains="not the mesh"):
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
    var between = Edge()  # interior, both ends on the boundary
    for e in mesh.edges():
        if mesh.is_boundary(e):
            boundary = e
        elif mesh.is_boundary(mesh.first_vertex(e)) and mesh.is_boundary(
            mesh.second_vertex(e)
        ):
            between = e
    with assert_raises(contains="boundary edge"):
        _ = mesh.separate_edge(boundary)
    with assert_raises(contains="not implemented"):
        _ = mesh.separate_edge(between)
    mesh.validate_connectivity()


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
    with assert_raises(contains="non-boundary face"):
        _ = mesh.remove_face_along_boundary(mesh.face(6))
    # one boundary edge, but vertex 6 is on the new hole: an hourglass
    assert_false(mesh.remove_face_along_boundary(mesh.face(4)))
    # beside the hole, its far vertices interior
    assert_true(mesh.remove_face_along_boundary(mesh.face(5)))
    mesh.validate_connectivity()
    assert_equal(mesh.n_interior_halfedges(), _interior_count(mesh))


def test_mutation_errors() raises:
    var quads = _grid(4, 4, False)
    with assert_raises(contains="requires triangular faces"):
        _ = quads.split_edge_triangular(quads.edge(4))
    with assert_raises(contains="neighborhood must be triangular"):
        _ = quads.collapse_edge_triangular(quads.edge(4))
    var bl = quads.as_face(quads.boundary_loop(0))
    with assert_raises(contains="boundary loop"):
        _ = quads.triangulate(bl)
    with assert_raises(contains="boundary loop"):
        _ = quads.insert_vertex(bl)
    var h = quads.halfedge(bl)
    with assert_raises(contains="not a boundary"):
        _ = quads.connect_vertices(h, quads.next(quads.next(h)))
    with assert_raises(contains="not implemented"):
        _ = quads.remove_edge(quads.edge(0))  # on the boundary
    var corner = quads.vertex(0)
    with assert_raises(contains="not implemented"):
        _ = quads.remove_vertex(corner)
    quads.validate_connectivity()
    assert_true(quads.is_compressed())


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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
