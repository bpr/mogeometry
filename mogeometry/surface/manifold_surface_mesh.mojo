# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# surface_mesh.h and .ipp, manifold_surface_mesh.h, halfedge_element_types.ipp
# (the navigation), src/surface/surface_mesh.cpp (with the element
# allocation, deletion, flip, and compress), and
# src/surface/manifold_surface_mesh.cpp (the mutations) (commit 019669d,
# MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the
# geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Defines `ManifoldSurfaceMesh`, geometry-central's halfedge mesh of an
oriented manifold surface with polygon faces, possibly with boundary.

Built from a list of faces, the mesh stores for each halfedge its next
halfedge, its tail vertex, and its face, and for each vertex and face one
halfedge. Twins are implicit (`twin(h)` is `h ^ 1`, `edge(h)` is `h / 2`),
and each hole is a boundary loop, stored as an extra face after the real
ones. Navigation is on the mesh, with handles (`Vertex`, `Halfedge`, ...)
as arguments. The element order (indices) is geometry-central's exactly, so
results can be compared with it element by element. On large input the
constructors run their steps in parallel (the twin-list constructor all of
them, the face-list one its check of the vertices' neighborhoods), each
chunk writing its own entries, so the mesh is the serial loops' (not in
geometry-central, which is serial).

Mutations (`flip()`, `split_edge_triangular()`, `collapse_edge_triangular()`,
`insert_vertex()`, `remove_vertex()`, ...) never renumber: new elements go
at the end and deleted ones are marked dead, so handles stay valid, and
containers catch up with `data.sync(mesh)`. `compress()` renumbers densely;
it bumps the mesh's generation (handles from before then fail the debug
checks) and logs the renumbering for `sync`. New elements are numbered
exactly as geometry-central numbers them. A mutating loop must not iterate
the mesh it changes: collect the handles first.

*Differences from geometry-central:* navigation and element queries are
mesh methods: `he.twin().vertex()` is `mesh.vertex(mesh.twin(he))`,
`v.degree()` is `mesh.degree(v)`, and `f.adjacent_vertices()` is
`mesh.adjacent_vertices(f)`. The general mesh (`SurfaceMesh`, with
`sibling` cycles, nonmanifold and unoriented meshes) is a type of its own,
not a base of this one, so queries geometry-central answers in general
(`is_manifold`, `is_oriented`) are constant here. Connectivity is stored as
`MESH_INDEX` (`Int32`), so a mesh has fewer than 2^31 halfedges. Invalid input
raises (geometry-central throws from `GC_SAFETY_ASSERT`, or skips the check when
built with `NGC_SAFETY_CHECKS`). In the mutations, `connect_vertices()`,
`insert_vertex()`, and `triangulate()` raise in a boundary loop;
`separate_edge()` handles an edge with both ends on the boundary, which
geometry-central throws on as not implemented (joining two boundary loops, or
splitting one). `compress()` keeps the last `DEFAULT_RENUMBERING_HISTORY`
renumberings (`set_renumbering_history()`): geometry-central's containers are
permuted by callbacks instead. A mutation that would outgrow `MESH_INDEX`
raises. Not yet ported: `get_vertex_manifold_status` and the other constant
status queries, the no-op `separate_nonmanifold_edges`,
`separate_nonmanifold_vertices`, and `greedily_orient_faces`, `MutationManager`
(it needs the geometry), and conversion to a general mesh
(`SurfaceMesh.to_manifold_mesh()` goes the other way).

*Where geometry-central is wrong:* its `separate_edge` steps around a
vertex by `next().next()`, and its `remove_face_along_boundary` fixes up
one vertex of the removed face; both are right only for triangles (on
other faces the first never returns). Here both handle any polygon, and
agree with it on triangles. Those two also leave geometry-central's
interior halfedge count (and `n_corners`) off by the halfedges that move
to the boundary; here the count stays right. Its
`collapse_edge_triangular` of a boundary edge whose interior halfedge
leaves an ear collapses the triangle's third edge instead, removing its
third vertex (not an end of the edge) and leaving the ear in that vertex's
place, so that a caller placing the returned vertex (its `MutationManager`)
moves the wrong one: remeshing and simplifying a flat square pulled a
corner across it. Here the ear itself is removed, and the edge's other end
survives. Its `validate_connectivity` bounds the gap between the faces and
the boundary loops by the number of live loops, so it rejects a mesh with
a deleted loop (one `separate_edge` joined into another) below the
last; here it uses the number of loop slots. After `compress()`,
geometry-central gives `BoundaryLoopData` the loops' renumbering backward,
so with two or more loops their values are reversed; here each value stays
with its loop.

Examples:

```mojo
var mesh = ManifoldSurfaceMesh(faces)
for v in mesh.vertices():
    for h in mesh.outgoing_halfedges(v):
        var w = mesh.tip_vertex(h)  # a neighbor of v
```
"""

from std.atomic import Atomic
from std.collections import Set

from molina.parallel import num_chunks, parallel_ranges

from mogeometry.errors import GeometryError
from mogeometry.surface.halfedge_element_types import (
    BoundaryLoop,
    BoundaryLoopData,
    Corner,
    CornerData,
    DiamondBoundary,
    Edge,
    EdgeAdjacentFaceNavigator,
    EdgeAdjacentHalfedgeNavigator,
    EdgeAdjacentInteriorHalfedgeNavigator,
    EdgeData,
    EdgeVertices,
    ElementRange,
    Face,
    FaceAdjacentCornerNavigator,
    FaceAdjacentEdgeNavigator,
    FaceAdjacentFaceNavigator,
    FaceAdjacentHalfedgeNavigator,
    FaceAdjacentVertexNavigator,
    FaceData,
    Halfedge,
    HalfedgeData,
    NavigationIterator,
    RangeFilter,
    Vertex,
    VertexAdjacentCornerNavigator,
    VertexAdjacentEdgeNavigator,
    VertexAdjacentFaceNavigator,
    VertexAdjacentVertexNavigator,
    VertexData,
    VertexIncomingHalfedgeNavigator,
    VertexOutgoingHalfedgeNavigator,
)
from mogeometry.utilities.disjoint_sets import DisjointSets
from mogeometry.utilities.element import (
    ElementHandle,
    ElementKind,
    ElementMesh,
    INVALID_IND,
    MESH_CHECKS,
    MESH_INDEX,
    MeshTag,
)
from mogeometry.utilities.parallel_utilities import (
    exclusive_scan,
    imm_ptr,
    mut_ptr,
)

comptime _Index = Scalar[MESH_INDEX]
"""A stored connectivity entry."""

comptime _MAX_INDEX = Int(_Index.max)
"""The largest index the storage holds."""


def _fnv1a(hash: UInt64, x: Int) -> UInt64:
    """Returns one step of 64-bit FNV-1a, over the eight bytes of `x`."""
    var h = hash
    var u = UInt64(x)
    for k in range(8):
        h = (h ^ ((u >> UInt64(8 * k)) & 0xFF)) * 0x100000001B3
    return h


comptime _PARALLEL_FACES = 16_384
"""The flat constructor's loops over fewer faces run serially."""

comptime _PARALLEL_SLOTS = 65_536
"""The flat constructor's loops over fewer sides run serially."""

comptime _PARALLEL_VERTICES = 2_048
"""The constructors' loops over fewer vertices run serially."""

comptime _HASH_BLOCK = 65_536
"""How many entries of the flat constructor's input each block of its hash
covers (fixed, so the hash does not depend on the number of threads)."""


def _hash_flat_input(
    face_start: List[Int], slot_vertex: List[Int], slot_twin: List[Int]
) -> UInt64:
    """Returns a hash of the flat constructor's input, for the mesh's id:
    blocks of each array hashed in parallel, then the blocks' hashes in
    order."""
    var n_starts = len(face_start)
    var n_slots = len(slot_vertex)
    var start_blocks = (n_starts + _HASH_BLOCK - 1) // _HASH_BLOCK
    var slot_blocks = (n_slots + _HASH_BLOCK - 1) // _HASH_BLOCK
    var n_blocks = start_blocks + slot_blocks
    var block_hash = List[UInt64](length=n_blocks, fill=0)
    var bp = mut_ptr(block_hash)
    var fs = imm_ptr(face_start)
    var sv = imm_ptr(slot_vertex)
    var st = imm_ptr(slot_twin)

    def blocks(
        chunk: Int, lo: Int, hi: Int
    ) {bp, fs, sv, st, n_starts, n_slots, start_blocks}:
        # SAFETY: the blocks' ranges are clipped to the lengths of the lists
        # (`slot_twin` is as long as `slot_vertex`), which outlive the loop, and
        # each chunk writes its own blocks' hashes.
        for b in range(lo, hi):
            var h = UInt64(0x9E3779B97F4A7C15) * UInt64(b + 1)
            if b < start_blocks:
                var i0 = b * _HASH_BLOCK
                for i in range(i0, min(i0 + _HASH_BLOCK, n_starts)):
                    h = _mix64(h, fs.unsafe_offset(i)[])
            else:
                var i0 = (b - start_blocks) * _HASH_BLOCK
                for i in range(i0, min(i0 + _HASH_BLOCK, n_slots)):
                    h = _mix64(h, sv.unsafe_offset(i)[])
                    h = _mix64(h, st.unsafe_offset(i)[])
            bp.unsafe_offset(b)[] = h

    parallel_ranges(n_blocks, 2, blocks)
    var hash: UInt64 = 0x84222325CBF29CE4
    hash = _fnv1a(hash, n_starts)
    hash = _fnv1a(hash, n_slots)
    for b in range(n_blocks):
        hash = _fnv1a(hash, Int(block_hash[b]))
    return hash


@inline(.always)
def _mix64(h: UInt64, x: Int) -> UInt64:
    """Returns one step of a word-at-a-time hash (a multiply and a
    xorshift per word, where FNV-1a takes eight multiplies)."""
    var m = (h ^ UInt64(x)) * 0xFF51AFD7ED558CCD
    return m ^ (m >> 32)


def _check_orbits_serial(
    he_next: List[_Index], he_vertex: List[_Index], v_halfedge: List[_Index]
) raises GeometryError:
    """Raises the constructors' error when a vertex's outgoing halfedges
    are not one orbit: the serial check, run when the parallel one fails,
    for its message."""
    var n_vertices = len(v_halfedge)
    var n_halfedges = len(he_next)
    var seen = List[Bool](length=n_halfedges, fill=False)
    for v in range(n_vertices):
        var first = Int(v_halfedge[v])
        var cur = first
        while True:
            if seen[cur]:
                raise GeometryError(
                    .internal,
                    (
                        "ManifoldSurfaceMesh: somehow encountered outgoing"
                        " halfedge before orbiting v"
                    ),
                )
            seen[cur] = True
            cur = Int(he_next[cur ^ 1])
            if cur == first:
                break
    for h in range(n_halfedges):
        if not seen[h]:
            raise GeometryError(
                .connectivity,
                (
                    t"ManifoldSurfaceMesh: mesh not manifold. Vertex"
                    t" {Int(he_vertex[h])} has disconnected neighborhoods"
                    t" incident (imagine an hourglass)"
                ),
            )


def _check_gluing_serial(
    face_start: List[Int],
    slot_vertex: List[Int],
    slot_twin: List[Int],
    slot_face: List[Int],
) raises GeometryError:
    """Raises the flat constructor's error for the first side (in order)
    whose gluing is wrong: the serial check, run when the parallel one
    fails, for its message."""
    var n_faces = len(face_start) - 1
    var n_slots = len(slot_vertex)
    for f in range(n_faces):
        var s0 = face_start[f]
        var s1 = face_start[f + 1]
        for s in range(s0, s1):
            var a = slot_vertex[s]
            var b = slot_vertex[s + 1 if s + 1 < s1 else s0]
            if a == b:
                raise GeometryError(
                    .connectivity,
                    t"ManifoldSurfaceMesh: self-edge in face list {a} -- {b}",
                )
            var t = slot_twin[s]
            if t < 0:
                continue
            if t >= n_slots:
                raise GeometryError(
                    .connectivity,
                    (
                        t"ManifoldSurfaceMesh: side {s - s0} of face {f} is"
                        t" glued to a side that does not exist"
                    ),
                )
            if slot_twin[t] != s:
                raise GeometryError(
                    .connectivity,
                    (
                        t"ManifoldSurfaceMesh: side {s - s0} of face {f} is"
                        t" glued to a side glued elsewhere"
                    ),
                )
            if t < s:
                continue  # the pair's ends were checked from t
            var tf = slot_face[t]
            var t_next = t + 1 if t + 1 < face_start[tf + 1] else face_start[tf]
            if slot_vertex[t] != b or slot_vertex[t_next] != a:
                raise GeometryError(
                    .connectivity,
                    (
                        t"ManifoldSurfaceMesh: side {s - s0} of face {f} is"
                        t" glued to a side between other vertices"
                    ),
                )


def _c_div2(x: Int) -> Int:
    """Returns `x / 2` rounded toward zero, as C++ divides `int`s."""
    return x // 2 if x >= 0 else -((-x) // 2)


comptime DEFAULT_RENUMBERING_HISTORY = 4
"""The number of `compress()` renumberings a mesh keeps for
`MeshData.sync`, unless `set_renumbering_history` changes it."""


struct _Renumbering(Copyable, Movable):
    """Records how one `compress()` renumbered each kind of element."""

    var generation: Int
    """The generation the compression started."""
    var maps: List[List[_Index]]
    """For each `ElementKind` (corners use the halfedges' entry), the old
    index of each new index; empty when the kind was not renumbered."""
    var sizes: List[Int]
    """For each `ElementKind`, the number of elements after."""

    def __init__(out self, generation: Int):
        """Starts a record with no maps for the compression that starts a
        generation."""
        self.generation = generation
        self.maps = List[List[_Index]]()
        self.sizes = List[Int]()
        for _ in range(ElementKind.BOUNDARY_LOOP + 1):
            self.maps.append(List[_Index]())
            self.sizes.append(0)

    def set(mut self, kind: Int, new_to_old: List[Int]):
        """Records a kind's map, or nothing if it is the identity."""
        self.sizes[kind] = len(new_to_old)
        var identity = True
        for i in range(len(new_to_old)):
            if new_to_old[i] != i:
                identity = False
                break
        if identity:
            return
        var m = List[_Index](capacity=len(new_to_old))
        for i in new_to_old:
            m.append(_Index(i))
        self.maps[kind] = m^


def _permuted(arr: List[_Index], new_to_old: List[Int]) -> List[_Index]:
    """Returns `arr` reordered: entry `i` of the result is
    `arr[new_to_old[i]]`."""
    var out = List[_Index](capacity=len(new_to_old))
    for i in new_to_old:
        out.append(arr[i])
    return out^


def _renumber(mut arr: List[_Index], old_to_new: List[Int]):
    """Replaces each index in `arr` by its new index (`INVALID_IND` stays)."""
    for i in range(len(arr)):
        var x = Int(arr[i])
        if x != INVALID_IND:
            arr[i] = _Index(old_to_new[x])


def _grow(mut arr: List[_Index], n: Int):
    """Extends `arr` to length `n` with `INVALID_IND`."""
    while len(arr) < n:
        arr.append(_Index(INVALID_IND))


@fieldwise_init
struct FaceSide(Equatable, TrivialRegisterPassable, Writable):
    """Names one side of a face in a face list: the halfedge from vertex
    `side` of face `face` to the next. `FaceSide()` names no side (a
    boundary), for `ManifoldSurfaceMesh(polygons, twins)`."""

    var face: Int
    """The face's index in the list, or -1."""
    var side: Int
    """The side's index in the face, or -1."""

    def __init__(out self):
        """Creates the side that names none."""
        self.face = -1
        self.side = -1

    def is_none(self) -> Bool:
        """Returns whether this names no side.

        Returns:
            True for `FaceSide()`.
        """
        return self.face < 0


struct SeparatedEdge(ImplicitlyCopyable, Movable):
    """Holds the two halfedges along an edge cut by `separate_edge()`."""

    var halfedge: Halfedge
    """The one where the edge's halfedge was."""
    var twin: Halfedge
    """The one where its twin was."""

    def __init__(out self, halfedge: Halfedge, twin: Halfedge):
        """Initializes the pair.

        Args:
            halfedge: The one where the edge's halfedge was.
            twin: The one where its twin was.
        """
        self.halfedge = halfedge
        self.twin = twin


struct ManifoldSurfaceMesh(Copyable, ElementMesh, Movable):
    """Represents a halfedge mesh of an oriented manifold surface,
    possibly with boundary, with polygon faces (geometry-central's
    `ManifoldSurfaceMesh`).

    Copies (`mesh.copy()`) have the same elements, and
    their handles are interchangeable. In debug builds, every method that
    takes a handle checks that it belongs to this mesh (see `owns()`).

    Examples:

    ```mojo
    var faces: List[List[Int]] = [[0, 1, 2], [0, 2, 3]]
    var mesh = ManifoldSurfaceMesh(faces)
    print(mesh.n_edges(), mesh.n_boundary_loops())  # 5 1
    ```
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _he_next_arr: List[_Index]
    """Each halfedge's next halfedge in its face (or boundary loop)."""
    var _he_vertex_arr: List[_Index]
    """Each halfedge's tail vertex."""
    var _he_face_arr: List[_Index]
    """Each halfedge's face; a boundary loop's halfedges hold its face
    index (`n_faces_capacity - 1 - loop index`)."""
    var _v_halfedge_arr: List[_Index]
    """An outgoing halfedge of each vertex: the interior one along the
    boundary, for a boundary vertex."""
    var _f_halfedge_arr: List[_Index]
    """A halfedge of each face, then of each boundary loop (from the back:
    loop 0 is the last entry)."""

    var _n_halfedges_count: Int
    """The number of live halfedges."""
    var _n_interior_halfedges_count: Int
    """The number of live halfedges in faces."""
    var _n_edges_count: Int
    """The number of live edges."""
    var _n_vertices_count: Int
    """The number of live vertices."""
    var _n_faces_count: Int
    """The number of live faces."""
    var _n_boundary_loops_count: Int
    """The number of live boundary loops."""

    var _n_vertices_capacity_count: Int
    """The size of the vertex arrays."""
    var _n_halfedges_capacity_count: Int
    """The size of the halfedge arrays."""
    var _n_edges_capacity_count: Int
    """Half the halfedge capacity."""
    var _n_faces_capacity_count: Int
    """The size of the face array (faces and boundary loops)."""

    var _n_vertices_fill_count: Int
    """One past the largest vertex index in use."""
    var _n_halfedges_fill_count: Int
    """One past the largest halfedge index in use."""
    var _n_edges_fill_count: Int
    """One past the largest edge index in use."""
    var _n_faces_fill_count: Int
    """Where the real faces end in the face array."""
    var _n_boundary_loops_fill_count: Int
    """How many boundary loops fill the face array from the back."""

    var _is_compressed: Bool
    """Whether every index space is dense."""
    var _modification_tick: Int
    """Counts changes to the mesh."""
    var _id: Int
    """The mesh's id (`MeshTag`): a hash of its input."""
    var _generation: Int
    """How many times the mesh has been compressed."""
    var _tag: Int
    """`MeshTag.make(_id, _generation)`, which handles carry in debug
    builds."""
    var _renumberings: List[_Renumbering]
    """The last renumberings `compress()` made, oldest first."""
    var _renumbering_history: Int
    """How many renumberings to keep."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, polygons: List[List[Int]]) raises GeometryError:
        """Builds a mesh from faces, each a list of 0-based vertex indices
        in counterclockwise order.

        Every index from 0 to the largest must appear in some face. Vertex
        and face indices are kept; edge `e` is the `e`-th distinct edge met
        reading the faces in order, and its halfedge `2e` points the way
        the first face to use it goes.

        Args:
            polygons: The faces.

        Raises:
            GeometryError: If a face has fewer than three vertices, an index is
                negative or unused, a face repeats a vertex consecutively, a
                directed edge appears twice (three faces at an edge, or two
                faces oriented inconsistently), a vertex is on two boundary
                loops or has disconnected neighborhoods (an hourglass), or the
                mesh has too many halfedges for `MESH_INDEX`.
        """
        # == Count, check, and hash the input
        var n_faces = len(polygons)
        var n_vertices = 0
        var n_slots = 0
        var hash: UInt64 = 0xCBF29CE484222325
        for f in range(n_faces):
            ref poly = polygons[f]
            if len(poly) < 3:
                raise GeometryError(
                    .connectivity,
                    (
                        t"ManifoldSurfaceMesh: face {f} has degree {len(poly)};"
                        t" faces must have degree >= 3"
                    ),
                )
            hash = _fnv1a(hash, len(poly))
            for v in poly:
                if v < 0:
                    raise GeometryError(
                        .connectivity,
                        t"ManifoldSurfaceMesh: negative vertex index {v}",
                    )
                n_vertices = max(n_vertices, v)
                hash = _fnv1a(hash, v)
            n_slots += len(poly)
        n_vertices += 1  # 0-based, so the count is the largest index + 1
        if (
            n_vertices > _MAX_INDEX
            or n_slots > _MAX_INDEX
            or n_faces > _MAX_INDEX
        ):
            raise GeometryError(
                .value, "ManifoldSurfaceMesh: too large for MESH_INDEX"
            )

        # == Each face-halfedge slot: its face's first slot, tail, and tip
        var face_start = List[Int](capacity=n_faces + 1)
        var tail = List[Int](capacity=n_slots)
        var tip = List[Int](capacity=n_slots)
        for f in range(n_faces):
            ref poly = polygons[f]
            face_start.append(len(tail))
            var d = len(poly)
            for k in range(d):
                var a = poly[k]
                var b = poly[(k + 1) % d]
                if a == b:
                    raise GeometryError(
                        .connectivity,
                        (
                            t"ManifoldSurfaceMesh: self-edge in face list"
                            t" {a} -- {b}"
                        ),
                    )
                tail.append(a)
                tip.append(b)
        face_start.append(n_slots)

        # == Slots sorted by (tail, tip), by two stable counting sorts, so a
        # directed edge's slot is found by binary search among its tail's
        # (geometry-central uses a hash map; the result is the same)
        var count = List[Int](length=n_vertices + 1, fill=0)
        for s in range(n_slots):
            count[tip[s] + 1] += 1
        for v in range(n_vertices):
            count[v + 1] += count[v]
        var by_tip = List[Int](length=n_slots, fill=0)
        for s in range(n_slots):
            by_tip[count[tip[s]]] = s
            count[tip[s]] += 1
        var tail_start = List[Int](length=n_vertices + 1, fill=0)
        for s in range(n_slots):
            tail_start[tail[s] + 1] += 1
        for v in range(n_vertices):
            tail_start[v + 1] += tail_start[v]
        var fill = tail_start.copy()
        var order = List[Int](length=n_slots, fill=0)
        for k in range(n_slots):
            var s = by_tip[k]
            order[fill[tail[s]]] = s
            fill[tail[s]] += 1
        for k in range(1, n_slots):
            var s = order[k]
            var r = order[k - 1]
            if tail[s] == tail[r] and tip[s] == tip[r]:
                raise GeometryError(
                    .connectivity,
                    (
                        t"ManifoldSurfaceMesh: duplicate edge in list"
                        t" {tail[s]} -- {tip[s]}"
                    ),
                )

        # == Walk the faces, creating halfedges and hooking up pointers
        var he_next = List[_Index]()
        var he_vertex = List[_Index]()
        var he_face = List[_Index]()
        var v_halfedge = List[_Index](length=n_vertices, fill=-1)
        var f_halfedge = List[_Index](length=n_faces, fill=-1)
        var he_of_slot = List[Int](length=n_slots, fill=INVALID_IND)
        var vertex_used = List[Bool](length=n_vertices, fill=False)
        for f in range(n_faces):
            var prev = INVALID_IND
            var first = INVALID_IND
            for s in range(face_start[f], face_start[f + 1]):
                var a = tail[s]
                var b = tip[s]
                vertex_used[a] = True
                # the twin's slot, if that directed edge appears
                var t = INVALID_IND
                var lo = tail_start[b]
                var hi = tail_start[b + 1]
                while lo < hi:
                    var mid = (lo + hi) // 2
                    if tip[order[mid]] < a:
                        lo = mid + 1
                    else:
                        hi = mid
                if lo < tail_start[b + 1] and tip[order[lo]] == a:
                    t = order[lo]
                var he: Int
                if t != INVALID_IND and he_of_slot[t] != INVALID_IND:
                    # the twin was created first
                    he = he_of_slot[t] ^ 1
                else:
                    # a new edge: halfedge 2e here, its twin 2e + 1
                    he = len(he_next)
                    if he + 1 > _MAX_INDEX:
                        raise GeometryError(
                            .value,
                            "ManifoldSurfaceMesh: too large for MESH_INDEX",
                        )
                    he_next.append(-1)
                    he_next.append(-1)
                    he_vertex.append(_Index(a))
                    he_vertex.append(_Index(b))
                    he_face.append(-1)
                    he_face.append(-1)
                he_of_slot[s] = he
                he_face[he] = _Index(f)
                v_halfedge[a] = _Index(he)
                if s == face_start[f]:
                    f_halfedge[f] = _Index(he)
                    first = he
                else:
                    he_next[prev] = _Index(he)
                prev = he
            he_next[prev] = _Index(first)

        self = Self(
            _he_next=he_next^,
            _he_vertex=he_vertex^,
            _he_face=he_face^,
            _v_halfedge=v_halfedge^,
            _f_halfedge=f_halfedge^,
            _vertex_used=vertex_used,
            _n_faces=n_faces,
            _hash=hash,
        )

    def __init__(
        out self, polygons: List[List[Int]], twins: List[List[FaceSide]]
    ) raises GeometryError:
        """Builds a mesh from faces and the gluing of their sides.

        `twins[f][k]` names the side glued to side `k` of face `f` (from
        `polygons[f][k]` to the next vertex), or is `FaceSide()` on the
        boundary. Unlike the face-list constructor, this can glue two faces
        along one of several edges between the same two vertices. Vertex
        and face indices are kept; edges are numbered in the order their
        first side is met, reading the faces in order, and halfedge `2e`
        is that side.

        Args:
            polygons: The faces, each a list of 0-based vertex indices in
                counterclockwise order.
            twins: For each face, the side glued to each of its sides.

        Raises:
            GeometryError: If `twins` is not shaped as `polygons`, gluing is not
                symmetric or joins sides whose ends differ, or for the
                face-list constructor's reasons (a face with fewer than
                three vertices, an unused or negative vertex, a non-manifold
                vertex).
        """
        var n_faces = len(polygons)
        if len(twins) != n_faces:
            raise GeometryError(
                .connectivity,
                (
                    "ManifoldSurfaceMesh: twin list should be same shape as"
                    " polygon list"
                ),
            )
        var face_start = List[Int](capacity=n_faces + 1)
        var n_slots = 0
        for f in range(n_faces):
            var d = len(polygons[f])
            if d < 3:
                raise GeometryError(
                    .connectivity,
                    (
                        t"ManifoldSurfaceMesh: face {f} has degree {d}; faces"
                        t" must have degree >= 3"
                    ),
                )
            if len(twins[f]) != d:
                raise GeometryError(
                    .connectivity,
                    (
                        "ManifoldSurfaceMesh: twin list should be same shape as"
                        " polygon list"
                    ),
                )
            face_start.append(n_slots)
            n_slots += d
        face_start.append(n_slots)
        var slot_vertex = List[Int](capacity=n_slots)
        var slot_twin = List[Int](capacity=n_slots)
        for f in range(n_faces):
            ref poly = polygons[f]
            for k in range(len(poly)):
                slot_vertex.append(poly[k])
                var t = twins[f][k]
                if t.is_none():
                    slot_twin.append(INVALID_IND)
                elif (
                    t.face >= n_faces
                    or t.side < 0
                    or t.side >= len(polygons[t.face])
                ):
                    raise GeometryError(
                        .connectivity,
                        (
                            t"ManifoldSurfaceMesh: side {k} of face {f} is"
                            t" glued to a side that does not exist"
                        ),
                    )
                else:
                    slot_twin.append(face_start[t.face] + t.side)
        self = Self(
            _face_start=face_start^,
            _slot_vertex=slot_vertex^,
            _slot_twin=slot_twin^,
        )

    def __init__(
        out self,
        *,
        var _face_start: List[Int],
        var _slot_vertex: List[Int],
        var _slot_twin: List[Int],
    ) raises GeometryError:
        """Builds a mesh from faces and the gluing of their sides, given as
        flat arrays (the twin-list constructor's work, and
        `SurfaceMesh.to_manifold_mesh()`'s).

        The steps run in parallel and give the serial walk's arrays: a side
        opens a new edge (halfedges `2e` and `2e + 1`, `e` counting such
        sides) unless its twin comes before it, and a vertex's halfedge is
        its last side's. The mesh's id hashes the input in fixed blocks, so
        it does not depend on the number of threads.

        Args:
            _face_start: Where each face's sides start in the other two
                arrays, then their length; every face has at least three.
            _slot_vertex: Each side's first vertex, face by face.
            _slot_twin: The side glued to each side (its index in these
                arrays), or -1 on the boundary.

        Raises:
            GeometryError: As the twin-list constructor does.
        """
        var face_start = _face_start^
        var slot_vertex = _slot_vertex^
        var slot_twin = _slot_twin^
        var n_faces = len(face_start) - 1
        var n_slots = len(slot_vertex)
        var fs = imm_ptr(face_start)
        var sv = imm_ptr(slot_vertex)
        var st = imm_ptr(slot_twin)

        # The steps run in parallel, each chunk writing its own entries, and
        # give the serial walk's arrays: a side opens a new edge (halfedge
        # 2e, in the order such sides come) unless its twin comes before it.
        # Checks that fail are rerun serially for their message.
        #
        # SAFETY: the lists these pointers and those below go to live until the
        # steps are over (see the end) and are not resized before. The callers'
        # `face_start` ascends from 0 to `n_slots`, so a face's sides are below
        # `n_slots`, the length of the other two, and every side is in one face.
        # The entries of `slot_vertex` and `slot_twin` are used as indices only
        # once the checks below have bounded them.

        # == Each side's face; the largest vertex index; negative ones
        # SAFETY: `faces_of_slots` writes the entry of every side, each being in
        # one face, before one is read.
        var slot_face = List[Int](unsafe_uninit_length=n_slots)
        var sfp = mut_ptr(slot_face)
        var n_face_chunks = max(1, num_chunks(n_faces, _PARALLEL_FACES))
        var chunk_max = List[Int](length=n_face_chunks, fill=-1)
        var cmp = mut_ptr(chunk_max)

        def faces_of_slots(chunk: Int, lo: Int, hi: Int) {fs, sv, sfp, cmp}:
            var largest = 0
            var negative = False
            # SAFETY: see above for `fs`, `sv`, and `sfp`; faces have distinct
            # sides, so no two chunks write one.
            for f in range(lo, hi):
                for s in range(
                    fs.unsafe_offset(f)[], fs.unsafe_offset(f + 1)[]
                ):
                    sfp.unsafe_offset(s)[] = f
                    var v = sv.unsafe_offset(s)[]
                    largest = max(largest, v)
                    negative = negative or v < 0
            # SAFETY: `chunk_max` has an entry per chunk.
            cmp.unsafe_offset(chunk)[] = -1 if negative else largest

        parallel_ranges(n_faces, _PARALLEL_FACES, faces_of_slots)
        var n_vertices = 0
        for c in range(n_face_chunks):
            if chunk_max[c] < 0 and n_faces > 0:
                for s in range(n_slots):
                    if slot_vertex[s] < 0:
                        raise GeometryError(
                            .connectivity,
                            (
                                t"ManifoldSurfaceMesh: negative vertex index"
                                t" {slot_vertex[s]}"
                            ),
                        )
            n_vertices = max(n_vertices, chunk_max[c])
        n_vertices += 1
        if (
            n_vertices > _MAX_INDEX
            or 2 * n_slots > _MAX_INDEX
            or n_faces > _MAX_INDEX
        ):
            raise GeometryError(
                .value, "ManifoldSurfaceMesh: too large for MESH_INDEX"
            )
        var hash = _hash_flat_input(face_start, slot_vertex, slot_twin)

        # == Check the gluing: symmetric, and between sides with the same
        # ends reversed
        var chunk_ok = List[Bool](length=n_face_chunks, fill=True)
        var okp = mut_ptr(chunk_ok)
        var sfi = imm_ptr(slot_face)

        def check_gluing(
            chunk: Int, lo: Int, hi: Int
        ) {fs, sv, st, sfi, okp, n_slots}:
            # SAFETY: see above for a face's sides. `t` is used only when in
            # `[0, n_slots)`, `slot_face` holds faces, and `t_next` is a side of
            # face `tf`. Each chunk writes its own `chunk_ok`.
            for f in range(lo, hi):
                var s0 = fs.unsafe_offset(f)[]
                var s1 = fs.unsafe_offset(f + 1)[]
                for s in range(s0, s1):
                    var a = sv.unsafe_offset(s)[]
                    var b = sv.unsafe_offset(s + 1 if s + 1 < s1 else s0)[]
                    var t = st.unsafe_offset(s)[]
                    if a == b or t >= n_slots:
                        okp.unsafe_offset(chunk)[] = False
                        return
                    if t < 0:
                        continue
                    if st.unsafe_offset(t)[] != s:
                        okp.unsafe_offset(chunk)[] = False
                        return
                    if t < s:
                        continue  # the pair's ends were checked from t
                    var tf = sfi.unsafe_offset(t)[]
                    var t_next = (
                        t + 1 if t + 1
                        < fs.unsafe_offset(tf + 1)[] else fs.unsafe_offset(tf)[]
                    )
                    if (
                        sv.unsafe_offset(t)[] != b
                        or sv.unsafe_offset(t_next)[] != a
                    ):
                        okp.unsafe_offset(chunk)[] = False
                        return

        parallel_ranges(n_faces, _PARALLEL_FACES, check_gluing)
        for c in range(n_face_chunks):
            if not chunk_ok[c]:
                _check_gluing_serial(
                    face_start, slot_vertex, slot_twin, slot_face
                )
                raise GeometryError(
                    .connectivity, "ManifoldSurfaceMesh: inconsistent gluing"
                )

        # == Number the halfedges: a side with no twin before it opens edge
        # e (halfedges 2e, 2e + 1), e counting such sides; its twin takes
        # 2e + 1
        var n_slot_chunks = max(1, num_chunks(n_slots, _PARALLEL_SLOTS))
        var opened = List[Int](length=n_slot_chunks, fill=0)
        var opp = mut_ptr(opened)

        def count_edges(chunk: Int, lo: Int, hi: Int) {st, opp}:
            var count = 0
            # SAFETY: `s` is below `n_slots`, and `opened` has an entry per
            # chunk.
            for s in range(lo, hi):
                var t = st.unsafe_offset(s)[]
                if t < 0 or t > s:
                    count += 1
            opp.unsafe_offset(chunk)[] = count

        parallel_ranges(n_slots, _PARALLEL_SLOTS, count_edges)
        var n_halfedges = 2 * exclusive_scan(opened)
        # SAFETY: `open_edges` writes the sides that open an edge, and
        # `close_edges` the others, whose twin comes before them (no side is its
        # own twin: the check of the gluing excludes it), before one is read.
        var he_of_slot = List[Int](unsafe_uninit_length=n_slots)
        var hp = mut_ptr(he_of_slot)
        var opi = imm_ptr(opened)

        def open_edges(chunk: Int, lo: Int, hi: Int) {st, hp, opi}:
            # SAFETY: `opened` has an entry per chunk (the loop is split as
            # `count_edges` was), and `s` is below `n_slots`.
            var e = opi.unsafe_offset(chunk)[]
            for s in range(lo, hi):
                var t = st.unsafe_offset(s)[]
                if t < 0 or t > s:
                    hp.unsafe_offset(s)[] = 2 * e
                    e += 1

        parallel_ranges(n_slots, _PARALLEL_SLOTS, open_edges)
        var hi_ = imm_ptr(he_of_slot)

        def close_edges(chunk: Int, lo: Int, hi: Int) {st, hp, hi_}:
            # SAFETY: `s` and `t` are below `n_slots`. `t` opened an edge, so
            # `open_edges` wrote its entry and no chunk writes it here.
            for s in range(lo, hi):
                var t = st.unsafe_offset(s)[]
                if t >= 0 and t < s:
                    hp.unsafe_offset(s)[] = hi_.unsafe_offset(t)[] ^ 1

        parallel_ranges(n_slots, _PARALLEL_SLOTS, close_edges)

        # == Hook up the halfedges, face by face; each vertex's halfedge is
        # that of its last side (the serial walk's last write)
        # SAFETY: `hook_up` writes every face, and every halfedge: the one of
        # each side, and the other of its edge, which is its twin's or, on the
        # boundary, written with it.
        var he_next = List[_Index](unsafe_uninit_length=n_halfedges)
        var he_vertex = List[_Index](unsafe_uninit_length=n_halfedges)
        var he_face = List[_Index](unsafe_uninit_length=n_halfedges)
        var f_halfedge = List[_Index](unsafe_uninit_length=n_faces)
        var last_slot = List[Int](length=n_vertices, fill=-1)
        var np_ = mut_ptr(he_next)
        var vp = mut_ptr(he_vertex)
        var fp = mut_ptr(he_face)
        var fhp = mut_ptr(f_halfedge)
        var lsp = mut_ptr(last_slot)

        def hook_up(
            chunk: Int, lo: Int, hi: Int
        ) {fs, sv, st, hi_, np_, vp, fp, fhp, lsp}:
            # SAFETY: see above for a face's sides. The sides' halfedges are
            # distinct and below `n_halfedges`, an even number, and an edge's
            # two are written by its sides alone (the tails by the side that
            # opens it), so no two chunks write one entry. A vertex is below
            # `n_vertices` (the largest index, plus one), and its entry of
            # `last_slot` is written atomically.
            for f in range(lo, hi):
                var s0 = fs.unsafe_offset(f)[]
                var s1 = fs.unsafe_offset(f + 1)[]
                fhp.unsafe_offset(f)[] = _Index(hi_.unsafe_offset(s0)[])
                for s in range(s0, s1):
                    var nxt = s + 1 if s + 1 < s1 else s0
                    var he = hi_.unsafe_offset(s)[]
                    var a = sv.unsafe_offset(s)[]
                    np_.unsafe_offset(he)[] = _Index(hi_.unsafe_offset(nxt)[])
                    fp.unsafe_offset(he)[] = _Index(f)
                    var t = st.unsafe_offset(s)[]
                    if t < 0 or t > s:
                        vp.unsafe_offset(he)[] = _Index(a)
                        vp.unsafe_offset(he ^ 1)[] = _Index(
                            sv.unsafe_offset(nxt)[]
                        )
                        if t < 0:
                            np_.unsafe_offset(he ^ 1)[] = -1
                            fp.unsafe_offset(he ^ 1)[] = -1
                    Atomic[Int].max(lsp.unsafe_offset(a), s)

        parallel_ranges(n_faces, _PARALLEL_FACES, hook_up)
        # SAFETY: `vertex_halfedges` writes the entries of every vertex.
        var v_halfedge = List[_Index](unsafe_uninit_length=n_vertices)
        var vertex_used = List[Bool](unsafe_uninit_length=n_vertices)
        var vhp = mut_ptr(v_halfedge)
        var vup = mut_ptr(vertex_used)
        var lsi = imm_ptr(last_slot)

        def vertex_halfedges(chunk: Int, lo: Int, hi: Int) {hi_, lsi, vhp, vup}:
            # SAFETY: `v` is below `n_vertices`, the length of `last_slot`,
            # `v_halfedge`, and `vertex_used`, and `last_slot` holds sides or
            # -1.
            for v in range(lo, hi):
                var s = lsi.unsafe_offset(v)[]
                vhp.unsafe_offset(v)[] = _Index(
                    hi_.unsafe_offset(s)[] if s >= 0 else -1
                )
                vup.unsafe_offset(v)[] = s >= 0

        parallel_ranges(n_vertices, _PARALLEL_VERTICES, vertex_halfedges)
        # the loops read these through pointers, which do not keep them
        _ = face_start^
        _ = slot_vertex^
        _ = slot_twin^
        _ = slot_face^
        _ = he_of_slot^
        _ = last_slot^
        _ = opened^

        self = Self(
            _he_next=he_next^,
            _he_vertex=he_vertex^,
            _he_face=he_face^,
            _v_halfedge=v_halfedge^,
            _f_halfedge=f_halfedge^,
            _vertex_used=vertex_used,
            _n_faces=n_faces,
            _hash=hash,
        )

    def __init__(
        out self,
        *,
        var _he_next: List[_Index],
        var _he_vertex: List[_Index],
        var _he_face: List[_Index],
        var _v_halfedge: List[_Index],
        var _f_halfedge: List[_Index],
        _vertex_used: List[Bool],
        _n_faces: Int,
        _hash: UInt64,
    ) raises GeometryError:
        """Finishes building a mesh from its halfedges in faces: checks
        that every vertex is used and manifold, creates the boundary loops,
        and sets the counts (the constructors' shared last step).

        Args:
            _he_next: Each halfedge's next in its face; -1 on the halfedges
                with no face yet (the boundary's).
            _he_vertex: Each halfedge's tail.
            _he_face: Each halfedge's face, or -1.
            _v_halfedge: An outgoing halfedge of each vertex.
            _f_halfedge: A halfedge of each face.
            _vertex_used: Whether each vertex is in a face.
            _n_faces: The number of faces.
            _hash: A hash of the input, for the mesh's id.

        Raises:
            GeometryError: If a vertex is unused, on two boundary loops, or has
                disconnected neighborhoods, or a boundary walk does not
                close.
        """
        var he_next = _he_next^
        var he_vertex = _he_vertex^
        var he_face = _he_face^
        var v_halfedge = _v_halfedge^
        var f_halfedge = _f_halfedge^
        var n_vertices = len(v_halfedge)
        var n_faces = _n_faces
        var hash = _hash
        for v in range(n_vertices):
            if not _vertex_used[v]:
                raise GeometryError(
                    .connectivity,
                    t"ManifoldSurfaceMesh: unreferenced vertex {v}",
                )

        # == Each boundary neighborhood must be a disk or a half-disk
        var n_halfedges = len(he_next)
        var on_boundary = List[Bool](length=n_vertices, fill=False)
        for h in range(n_halfedges):
            if Int(he_next[h]) == INVALID_IND:
                var v = Int(he_vertex[h])
                if on_boundary[v]:
                    raise GeometryError(
                        .connectivity,
                        (
                            t"ManifoldSurfaceMesh: vertex {v} appears in more"
                            t" than one boundary loop"
                        ),
                    )
                on_boundary[v] = True

        # == Resolve boundary loops: the halfedges with no face yet
        var n_interior = n_halfedges
        var n_loops = 0
        for i in range(n_halfedges):
            if Int(he_face[i]) != INVALID_IND:
                continue
            var loop_face = n_faces + n_loops
            f_halfedge.append(_Index(i))
            n_loops += 1
            # walk around the loop (clockwise)
            var cur = i
            var prev: Int
            var loop_count = 0
            while True:
                he_face[cur] = _Index(loop_face)
                # the twin is interior and on the boundary: make it its
                # vertex's halfedge
                var cur_t = cur ^ 1
                v_halfedge[Int(he_vertex[cur_t])] = _Index(cur_t)
                n_interior -= 1
                prev = cur
                cur = Int(he_next[cur ^ 1]) ^ 1
                var inner = 0
                while Int(he_face[cur]) != INVALID_IND:
                    if cur == i:
                        break
                    cur = Int(he_next[cur]) ^ 1
                    inner += 1
                    if inner >= n_halfedges:
                        raise GeometryError(
                            .connectivity,
                            "ManifoldSurfaceMesh: boundary infinite loop orbit",
                        )
                he_next[cur] = _Index(prev)
                loop_count += 1
                if loop_count >= n_halfedges:
                    raise GeometryError(
                        .connectivity,
                        "ManifoldSurfaceMesh: boundary infinite loop",
                    )
                if cur == i:
                    break

        # == Each vertex's outgoing halfedges must form one orbit: walked
        # in parallel, each orbit within its vertex's halfedges and the
        # orbits' lengths summing to the halfedges' number (so every
        # halfedge is met once); rerun serially for the message
        var n_vertex_chunks = max(1, num_chunks(n_vertices, _PARALLEL_VERTICES))
        var walked = List[Int](length=n_vertex_chunks, fill=-1)
        var wp = mut_ptr(walked)
        var np_ = imm_ptr(he_next)
        var vp = imm_ptr(he_vertex)
        var vhp = imm_ptr(v_halfedge)

        def walk_orbits(
            chunk: Int, lo: Int, hi: Int
        ) {wp, np_, vp, vhp, n_halfedges}:
            var total = 0
            # SAFETY: `v` is below `n_vertices`, the length of `v_halfedge`.
            # `cur` is checked to be below `n_halfedges`, the length of
            # `he_next` and `he_vertex`; that is even, so `cur ^ 1` is too. The
            # lists outlive the loop, and `walked` has an entry per chunk.
            for v in range(lo, hi):
                var first = Int(vhp.unsafe_offset(v)[])
                if first < 0 or first >= n_halfedges:
                    return  # walked stays -1: failed
                var cur = first
                while True:
                    total += 1
                    if Int(vp.unsafe_offset(cur)[]) != v or total > n_halfedges:
                        return
                    cur = Int(np_.unsafe_offset(cur ^ 1)[])
                    if cur < 0 or cur >= n_halfedges:
                        return
                    if cur == first:
                        break
            wp.unsafe_offset(chunk)[] = total

        parallel_ranges(n_vertices, _PARALLEL_VERTICES, walk_orbits)
        var n_walked = 0
        var orbits_ok = True
        for c in range(n_vertex_chunks):
            orbits_ok = orbits_ok and walked[c] >= 0
            n_walked += walked[c]
        if n_vertices > 0 and (not orbits_ok or n_walked != n_halfedges):
            _check_orbits_serial(he_next, he_vertex, v_halfedge)
            raise GeometryError(
                .connectivity,
                "ManifoldSurfaceMesh: vertex orbits are inconsistent",
            )

        self._he_next_arr = he_next^
        self._he_vertex_arr = he_vertex^
        self._he_face_arr = he_face^
        self._v_halfedge_arr = v_halfedge^
        self._f_halfedge_arr = f_halfedge^
        self._n_halfedges_count = n_halfedges
        self._n_interior_halfedges_count = n_interior
        self._n_edges_count = n_halfedges // 2
        self._n_vertices_count = n_vertices
        self._n_faces_count = n_faces
        self._n_boundary_loops_count = n_loops
        self._n_vertices_capacity_count = n_vertices
        self._n_halfedges_capacity_count = n_halfedges
        self._n_edges_capacity_count = n_halfedges // 2
        self._n_faces_capacity_count = n_faces + n_loops
        self._n_vertices_fill_count = n_vertices
        self._n_halfedges_fill_count = n_halfedges
        self._n_edges_fill_count = n_halfedges // 2
        self._n_faces_fill_count = n_faces
        self._n_boundary_loops_fill_count = n_loops
        self._is_compressed = True
        self._modification_tick = 1
        self._id = MeshTag.id_from_hash(hash)
        self._generation = 0
        self._tag = MeshTag.make(self._id, self._generation)
        self._renumberings = List[_Renumbering]()
        self._renumbering_history = DEFAULT_RENUMBERING_HISTORY

    def __init__(
        out self,
        *,
        _raw_he_next: List[Int],
        _raw_he_vertex: List[Int],
        _raw_he_face: List[Int],
        _raw_v_halfedge: List[Int],
        _raw_f_halfedge: List[Int],
        _raw_n_boundary_loops: Int,
    ) raises GeometryError:
        """Builds a mesh from its raw arrays, deleted elements included
        (`INVALID_IND` where geometry-central stores it), as
        `RichSurfaceMeshData` stores them: geometry-central's array
        constructor, which trusts its input; this one checks every index
        and then the connectivity.

        Args:
            _raw_he_next: Each halfedge's next (`INVALID_IND` if deleted).
            _raw_he_vertex: Each halfedge's tail.
            _raw_he_face: Each halfedge's face, or boundary loop's face
                index (counted from the end of `_raw_f_halfedge`).
            _raw_v_halfedge: Each vertex's halfedge (`INVALID_IND` if
                deleted).
            _raw_f_halfedge: Each face's halfedge, then each boundary
                loop's, the last loop first (`INVALID_IND` if deleted).
            _raw_n_boundary_loops: How many entries of `_raw_f_halfedge`
                are boundary loops'.

        Raises:
            GeometryError: If the arrays' lengths disagree, an index is out of
                range, or the connectivity is inconsistent.
        """
        var n_he = len(_raw_he_next)
        var n_v = len(_raw_v_halfedge)
        var cap_f = len(_raw_f_halfedge)
        var n_bl = _raw_n_boundary_loops
        var n_f = cap_f - n_bl
        if (
            n_he % 2 != 0
            or len(_raw_he_vertex) != n_he
            or len(_raw_he_face) != n_he
            or n_bl < 0
            or n_f < 0
        ):
            raise GeometryError(
                .connectivity,
                "ManifoldSurfaceMesh: raw arrays of inconsistent lengths",
            )
        if n_he > _MAX_INDEX or n_v > _MAX_INDEX or cap_f > _MAX_INDEX:
            raise GeometryError(
                .value, "ManifoldSurfaceMesh: too large for MESH_INDEX"
            )

        def bad(what: String, i: Int, value: Int) -> GeometryError:
            return GeometryError(
                .connectivity,
                (
                    t"ManifoldSurfaceMesh: raw {what}[{i}] = {value} is out of"
                    t" range"
                ),
            )

        var hash: UInt64 = 0x9E3779B97F4A7C15
        for i in range(n_he):
            var nx = _raw_he_next[i]
            hash = _fnv1a(hash, nx)
            if nx == INVALID_IND:
                continue
            if nx < 0 or nx >= n_he:
                raise bad("he_next", i, nx)
            var v = _raw_he_vertex[i]
            if v < 0 or v >= n_v:
                raise bad("he_vertex", i, v)
            var f = _raw_he_face[i]
            if f < 0 or f >= cap_f:
                raise bad("he_face", i, f)
            hash = _fnv1a(_fnv1a(hash, v), f)
        for i in range(n_v):
            var h = _raw_v_halfedge[i]
            if h != INVALID_IND and (h < 0 or h >= n_he):
                raise bad("v_halfedge", i, h)
        for i in range(cap_f):
            var h = _raw_f_halfedge[i]
            if h != INVALID_IND and (h < 0 or h >= n_he):
                raise bad("f_halfedge", i, h)

        def stored(values: List[Int]) -> List[_Index]:
            var out = List[_Index](capacity=len(values))
            for x in values:
                out.append(_Index(x))
            return out^

        self._he_next_arr = stored(_raw_he_next)
        self._he_vertex_arr = stored(_raw_he_vertex)
        self._he_face_arr = stored(_raw_he_face)
        self._v_halfedge_arr = stored(_raw_v_halfedge)
        self._f_halfedge_arr = stored(_raw_f_halfedge)
        # geometry-central's counts: everything allocated is filled, then
        # the deleted elements are subtracted
        var compressed = True
        var n_live_v = 0
        for i in range(n_v):
            if _raw_v_halfedge[i] != INVALID_IND:
                n_live_v += 1
        var n_live_he = 0
        var n_interior = 0
        for i in range(n_he):
            if _raw_he_next[i] != INVALID_IND:
                n_live_he += 1
                if _raw_he_face[i] < n_f:
                    n_interior += 1
        var n_live_e = 0
        for i in range(n_he // 2):
            if _raw_he_next[2 * i] != INVALID_IND:
                n_live_e += 1
        var n_live_f = 0
        for i in range(n_f):
            if _raw_f_halfedge[i] != INVALID_IND:
                n_live_f += 1
        var n_live_bl = 0
        for i in range(n_f, cap_f):
            if _raw_f_halfedge[i] != INVALID_IND:
                n_live_bl += 1
        if (
            n_live_v < n_v
            or n_live_he < n_he
            or n_live_f < n_f
            or n_live_bl < n_bl
        ):
            compressed = False
        self._n_halfedges_count = n_live_he
        self._n_interior_halfedges_count = n_interior
        self._n_edges_count = n_live_e
        self._n_vertices_count = n_live_v
        self._n_faces_count = n_live_f
        self._n_boundary_loops_count = n_live_bl
        self._n_vertices_capacity_count = n_v
        self._n_halfedges_capacity_count = n_he
        self._n_edges_capacity_count = n_he // 2
        self._n_faces_capacity_count = cap_f
        self._n_vertices_fill_count = n_v
        self._n_halfedges_fill_count = n_he
        self._n_edges_fill_count = n_he // 2
        self._n_faces_fill_count = n_f
        self._n_boundary_loops_fill_count = n_bl
        self._is_compressed = compressed
        self._modification_tick = 1
        self._id = MeshTag.id_from_hash(hash)
        self._generation = 0
        self._tag = MeshTag.make(self._id, self._generation)
        self._renumberings = List[_Renumbering]()
        self._renumbering_history = DEFAULT_RENUMBERING_HISTORY
        self.validate_connectivity()

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def element_capacity(self, kind: Int) -> Int:
        """Returns the number of elements of a kind a container must hold.

        Args:
            kind: An `ElementKind` value.

        Returns:
            The capacity for that kind.
        """
        if kind == ElementKind.VERTEX:
            return self.n_vertices_capacity()
        if kind == ElementKind.HALFEDGE or kind == ElementKind.CORNER:
            return self.n_halfedges_capacity()
        if kind == ElementKind.EDGE:
            return self.n_edges_capacity()
        if kind == ElementKind.FACE:
            return self.n_faces_capacity()
        return self.n_boundary_loops_capacity()

    @inline(.always)
    def mesh_tag(self) -> Int:
        """Returns the mesh's tag (`MeshTag`), which its handles carry in debug
        builds.

        Returns:
            The tag.
        """
        return self._tag

    def mesh_generation(self) -> Int:
        """Returns how many times the mesh has been compressed (and renumbered).

        Returns:
            The generation, 0 for a mesh never compressed.
        """
        return self._generation

    def renumbering(
        self, kind: Int, generation: Int
    ) raises GeometryError -> List[Int]:
        """Returns how the `compress()` that started a generation renumbered the
        elements of a kind (what `MeshData.sync` applies).

        Args:
            kind: An `ElementKind` value.
            generation: The generation the compression started (1 for the
                first).

        Returns:
            For each new index, the old index of its element.

        Raises:
            GeometryError: If the mesh no longer keeps that renumbering (see
                `set_renumbering_history`) or has not reached that generation.
        """
        var k = ElementKind.HALFEDGE if kind == ElementKind.CORNER else kind
        for ref r in self._renumberings:
            if r.generation == generation:
                var out = List[Int](capacity=r.sizes[k])
                if len(r.maps[k]) == 0:
                    for i in range(r.sizes[k]):
                        out.append(i)
                else:
                    for i in r.maps[k]:
                        out.append(Int(i))
                return out^
        raise GeometryError(
            .mismatch,
            (
                t"ManifoldSurfaceMesh: no renumbering for generation"
                t" {generation} (the mesh is at generation"
                t" {self._generation} and keeps the last"
                t" {self._renumbering_history}; sync containers before"
                t" compressing again, or raise set_renumbering_history)"
            ),
        )

    def has_element(self, kind: Int, index: Int) -> Bool:
        """Returns whether an index holds an element of a kind: in range,
        not deleted, and for a corner, an interior halfedge.

        Args:
            kind: An `ElementKind` value.
            index: An index.

        Returns:
            True if the element iterators of the kind visit the index.
        """
        if index < 0:
            return False
        if kind == ElementKind.VERTEX:
            return (
                index < self._n_vertices_fill_count
                and Int(self._v_halfedge_arr[index]) != INVALID_IND
            )
        if kind == ElementKind.HALFEDGE or kind == ElementKind.CORNER:
            if (
                index >= self._n_halfedges_fill_count
                or Int(self._he_next_arr[index]) == INVALID_IND
            ):
                return False
            return (
                kind == ElementKind.HALFEDGE
                or not self._face_is_boundary_loop(
                    Int(self._he_face_arr[index])
                )
            )
        if kind == ElementKind.EDGE:
            return (
                index < self._n_edges_fill_count
                and Int(self._he_next_arr[2 * index]) != INVALID_IND
            )
        if kind == ElementKind.FACE:
            return (
                index < self._n_faces_fill_count
                and Int(self._f_halfedge_arr[index]) != INVALID_IND
            )
        if kind == ElementKind.BOUNDARY_LOOP:
            return (
                index < self._n_boundary_loops_fill_count
                and Int(
                    self._f_halfedge_arr[
                        self._n_faces_capacity_count - 1 - index
                    ]
                )
                != INVALID_IND
            )
        return False

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    # --- Element counts, capacities, and index sizes ---

    def n_halfedges(self) -> Int:
        """Returns the number of halfedges, interior and exterior.

        Returns:
            The count.
        """
        return self._n_halfedges_count

    def n_interior_halfedges(self) -> Int:
        """Returns the number of halfedges in faces.

        Returns:
            The count.
        """
        return self._n_interior_halfedges_count

    def n_exterior_halfedges(self) -> Int:
        """Returns the number of halfedges in boundary loops.

        Returns:
            The count.
        """
        return self._n_halfedges_count - self._n_interior_halfedges_count

    def n_corners(self) -> Int:
        """Returns the number of corners (interior halfedges).

        Returns:
            The count.
        """
        return self._n_interior_halfedges_count

    def n_vertices(self) -> Int:
        """Returns the number of vertices.

        Returns:
            The count.
        """
        return self._n_vertices_count

    def n_interior_vertices(self) -> Int:
        """Returns the number of vertices not on the boundary (O(n)).

        Returns:
            The count.
        """
        var n = 0
        for v in self.vertices():
            if not self.is_boundary(v):
                n += 1
        return n

    def n_edges(self) -> Int:
        """Returns the number of edges.

        Returns:
            The count.
        """
        return self._n_edges_count

    def n_faces(self) -> Int:
        """Returns the number of faces (not counting boundary loops).

        Returns:
            The count.
        """
        return self._n_faces_count

    def n_boundary_loops(self) -> Int:
        """Returns the number of boundary loops (holes).

        Returns:
            The count.
        """
        return self._n_boundary_loops_count

    def n_halfedges_capacity(self) -> Int:
        """Returns the number of halfedges the arrays have room for.

        Returns:
            The capacity.
        """
        return self._n_halfedges_capacity_count

    def n_corners_capacity(self) -> Int:
        """Returns the number of corners the arrays have room for.

        Returns:
            The capacity (the halfedges').
        """
        return self._n_halfedges_capacity_count

    def n_vertices_capacity(self) -> Int:
        """Returns the number of vertices the arrays have room for.

        Returns:
            The capacity.
        """
        return self._n_vertices_capacity_count

    def n_edges_capacity(self) -> Int:
        """Returns the number of edges the arrays have room for.

        Returns:
            The capacity.
        """
        return self._n_edges_capacity_count

    def n_faces_capacity(self) -> Int:
        """Returns the number of faces the arrays have room for (boundary loops
        take the rest).

        Returns:
            The capacity.
        """
        return self._n_faces_capacity_count - self._n_boundary_loops_fill_count

    def n_boundary_loops_capacity(self) -> Int:
        """Returns the number of boundary loops the arrays have room for.

        Returns:
            The capacity.
        """
        return self._n_faces_capacity_count - self._n_faces_fill_count

    def halfedge_index_size(self) -> Int:
        """Returns one past the largest halfedge index in use.

        Returns:
            The index size.
        """
        return self._n_halfedges_fill_count

    def corner_index_size(self) -> Int:
        """Returns at least one past the largest corner index in use (it may be
        one more, as in geometry-central).

        Returns:
            The index size.
        """
        return self._n_halfedges_fill_count

    def vertex_index_size(self) -> Int:
        """Returns one past the largest vertex index in use.

        Returns:
            The index size.
        """
        return self._n_vertices_fill_count

    def edge_index_size(self) -> Int:
        """Returns one past the largest edge index in use.

        Returns:
            The index size.
        """
        return self._n_edges_fill_count

    def face_index_size(self) -> Int:
        """Returns one past the largest face index in use (boundary loops' face
        indices come after).

        Returns:
            The index size.
        """
        return self._n_faces_fill_count

    def boundary_loop_index_size(self) -> Int:
        """Returns one past the largest boundary loop index in use.

        Returns:
            The index size.
        """
        return self._n_boundary_loops_fill_count

    def is_compressed(self) -> Bool:
        """Returns whether every index space is dense (no deleted elements).

        Returns:
            True for a mesh that has not lost elements since it was built
            or compressed.
        """
        return self._is_compressed

    # --- Tags and checks ---

    def set_renumbering_history(mut self, n: Int):
        """Sets how many `compress()` renumberings the mesh keeps, so that
        a container not synced since then can still catch up.

        The default is `DEFAULT_RENUMBERING_HISTORY`. Each renumbering costs
        about four bytes per element; 0 means a container must be synced
        before the mesh is compressed, or it can no longer be.

        Args:
            n: The number to keep (at least 0).
        """
        self._renumbering_history = max(n, 0)
        self._trim_renumberings()

    def modification_tick(self) -> Int:
        """Returns a count that changes whenever the mesh does
        (geometry-central's `modification_tick`, which is protected there).

        Returns:
            The count.
        """
        return self._modification_tick

    def owns[kind: Int](self, e: ElementHandle[kind]) -> Bool:
        """Returns whether a handle can be used with this mesh: its index is in
        range and, in debug builds, it carries this mesh's tag or none.

        Mesh methods assert this of every handle they take (in debug
        builds); `owns()` is the same check, without stopping the program.

        Parameters:
            kind: The `ElementKind` of the handle.

        Args:
            e: The handle.

        Returns:
            True if the handle is valid here.
        """
        var ok = 0 <= e.index() < self._index_size[kind]()
        comptime if MESH_CHECKS:
            ok = ok and (e.tag() == 0 or e.tag() == self._tag)
        return ok

    # --- Elements by index, and all elements of a kind ---

    def vertex(self, index: Int) -> Vertex:
        """Returns the vertex with an index (meaningful when the mesh is
        compressed).

        Args:
            index: The index.

        Returns:
            Its handle.
        """
        return self._vertex_at(self._check(Vertex(index)))

    def halfedge(self, index: Int) -> Halfedge:
        """Returns the halfedge with an index.

        Args:
            index: The index.

        Returns:
            Its handle.
        """
        return self._halfedge_at(self._check(Halfedge(index)))

    def corner(self, index: Int) -> Corner:
        """Returns the corner with an index (its halfedge's).

        Args:
            index: The index.

        Returns:
            Its handle.
        """
        return Corner(index=self._check(Corner(index)), tag=self._tag)

    def edge(self, index: Int) -> Edge:
        """Returns the edge with an index.

        Args:
            index: The index.

        Returns:
            Its handle.
        """
        return Edge(index=self._check(Edge(index)), tag=self._tag)

    def face(self, index: Int) -> Face:
        """Returns the face with an index (boundary loops' face indices come
        after the faces').

        Args:
            index: The index.

        Returns:
            Its handle.
        """
        return self._face_at(self._check(Face(index)))

    def boundary_loop(self, index: Int) -> BoundaryLoop:
        """Returns the boundary loop with an index.

        Args:
            index: The index.

        Returns:
            Its handle.
        """
        return BoundaryLoop(
            index=self._check(BoundaryLoop(index)), tag=self._tag
        )

    def vertices(
        ref self,
    ) -> ElementRange[ElementKind.VERTEX, RangeFilter.ALL, origin_of(self)]:
        """Returns every vertex, by index.

        Returns:
            An iterator over the vertices.
        """
        return ElementRange[ElementKind.VERTEX, RangeFilter.ALL](
            Pointer(to=self), self._n_vertices_fill_count
        )

    def halfedges(
        ref self,
    ) -> ElementRange[ElementKind.HALFEDGE, RangeFilter.ALL, origin_of(self)]:
        """Returns every halfedge, by index.

        Returns:
            An iterator over the halfedges.
        """
        return ElementRange[ElementKind.HALFEDGE, RangeFilter.ALL](
            Pointer(to=self), self._n_halfedges_fill_count
        )

    def interior_halfedges(
        ref self,
    ) -> ElementRange[
        ElementKind.HALFEDGE, RangeFilter.INTERIOR, origin_of(self)
    ]:
        """Returns every halfedge in a face, by index.

        Returns:
            An iterator over the interior halfedges.
        """
        return ElementRange[ElementKind.HALFEDGE, RangeFilter.INTERIOR](
            Pointer(to=self), self._n_halfedges_fill_count
        )

    def exterior_halfedges(
        ref self,
    ) -> ElementRange[
        ElementKind.HALFEDGE, RangeFilter.EXTERIOR, origin_of(self)
    ]:
        """Returns every halfedge in a boundary loop, by index.

        Returns:
            An iterator over the exterior halfedges.
        """
        return ElementRange[ElementKind.HALFEDGE, RangeFilter.EXTERIOR](
            Pointer(to=self), self._n_halfedges_fill_count
        )

    def corners(
        ref self,
    ) -> ElementRange[ElementKind.CORNER, RangeFilter.ALL, origin_of(self)]:
        """Returns every corner, by index.

        Returns:
            An iterator over the corners.
        """
        return ElementRange[ElementKind.CORNER, RangeFilter.ALL](
            Pointer(to=self), self._n_halfedges_fill_count
        )

    def edges(
        ref self,
    ) -> ElementRange[ElementKind.EDGE, RangeFilter.ALL, origin_of(self)]:
        """Returns every edge, by index.

        Returns:
            An iterator over the edges.
        """
        return ElementRange[ElementKind.EDGE, RangeFilter.ALL](
            Pointer(to=self), self._n_edges_fill_count
        )

    def faces(
        ref self,
    ) -> ElementRange[ElementKind.FACE, RangeFilter.ALL, origin_of(self)]:
        """Returns every face (not boundary loops), by index.

        Returns:
            An iterator over the faces.
        """
        return ElementRange[ElementKind.FACE, RangeFilter.ALL](
            Pointer(to=self), self._n_faces_fill_count
        )

    def boundary_loops(
        ref self,
    ) -> ElementRange[
        ElementKind.BOUNDARY_LOOP, RangeFilter.ALL, origin_of(self)
    ]:
        """Returns every boundary loop, by index.

        Returns:
            An iterator over the boundary loops.
        """
        return ElementRange[ElementKind.BOUNDARY_LOOP, RangeFilter.ALL](
            Pointer(to=self), self._n_boundary_loops_fill_count
        )

    # --- Halfedges ---

    @inline(.always)
    def twin(self, h: Halfedge) -> Halfedge:
        """Returns the other halfedge of `h`'s edge.

        Args:
            h: A halfedge.

        Returns:
            Its twin.
        """
        return self._halfedge_at(self._check(h) ^ 1)

    @inline(.always)
    def sibling(self, h: Halfedge) -> Halfedge:
        """Returns the next halfedge around `h`'s edge: its twin, in a manifold
        mesh.

        Args:
            h: A halfedge.

        Returns:
            Its twin.
        """
        return self.twin(h)

    @inline(.always)
    def next(self, h: Halfedge) -> Halfedge:
        """Returns the next halfedge around `h`'s face (or boundary loop).

        Args:
            h: A halfedge.

        Returns:
            The next halfedge.
        """
        return self._halfedge_at(Int(self._he_next_arr[self._check(h)]))

    @inline(.always)
    def vertex(self, h: Halfedge) -> Vertex:
        """Returns the vertex `h` leaves (its tail).

        Args:
            h: A halfedge.

        Returns:
            Its tail vertex.
        """
        return self._vertex_at(Int(self._he_vertex_arr[self._check(h)]))

    @inline(.always)
    def tail_vertex(self, h: Halfedge) -> Vertex:
        """Returns the vertex `h` leaves.

        Args:
            h: A halfedge.

        Returns:
            Its tail vertex.
        """
        return self.vertex(h)

    @inline(.always)
    def tip_vertex(self, h: Halfedge) -> Vertex:
        """Returns the vertex `h` points to.

        Args:
            h: A halfedge.

        Returns:
            Its tip vertex.
        """
        return self.vertex(self.next(h))

    @inline(.always)
    def next_outgoing_neighbor(self, h: Halfedge) -> Halfedge:
        """Returns the next halfedge leaving `h`'s tail (`next(twin(h))`).

        Args:
            h: A halfedge.

        Returns:
            The next outgoing halfedge.
        """
        return self.next(self.twin(h))

    @inline(.always)
    def next_incoming_neighbor(self, h: Halfedge) -> Halfedge:
        """Returns the next halfedge arriving at `h`'s tip (`twin(next(h))`).

        Args:
            h: A halfedge.

        Returns:
            The next incoming halfedge.
        """
        return self.twin(self.next(h))

    @inline(.always)
    def edge(self, h: Halfedge) -> Edge:
        """Returns the edge `h` is a side of.

        Args:
            h: A halfedge.

        Returns:
            Its edge.
        """
        return Edge(index=self._check(h) // 2, tag=self._tag)

    @inline(.always)
    def face(self, h: Halfedge) -> Face:
        """Returns the face `h` is in: a boundary loop's face (see
        `is_boundary_loop`) if `h` is exterior.

        Args:
            h: A halfedge.

        Returns:
            Its face.
        """
        return self._face_at(Int(self._he_face_arr[self._check(h)]))

    @inline(.always)
    def corner(self, h: Halfedge) -> Corner:
        """Returns the corner at `h`'s tail in its face (meaningful for interior
        halfedges).

        Args:
            h: A halfedge.

        Returns:
            Its corner.
        """
        return Corner(index=self._check(h), tag=self._tag)

    def is_dead(self, h: Halfedge) -> Bool:
        """Returns whether `h` was deleted.

        Args:
            h: A halfedge.

        Returns:
            True if it is no longer part of the mesh.
        """
        return Int(self._he_next_arr[self._check(h)]) == INVALID_IND

    @inline(.always)
    def is_interior(self, h: Halfedge) -> Bool:
        """Returns whether `h` is in a face (rather than a boundary loop).

        Args:
            h: A halfedge.

        Returns:
            True if interior.
        """
        return not self._face_is_boundary_loop(
            Int(self._he_face_arr[self._check(h)])
        )

    def orientation(self, h: Halfedge) -> Bool:
        """Returns whether `h` points the same way as its edge's halfedge.

        Args:
            h: A halfedge.

        Returns:
            True if `h` is its edge's halfedge.
        """
        return self._check(h) % 2 == 0

    def prev_orbit_face(self, h: Halfedge) -> Halfedge:
        """Returns the halfedge before `h` in its face, found by walking around
        it.

        Args:
            h: A halfedge.

        Returns:
            The halfedge whose `next` is `h`.
        """
        var cur = h
        while True:
            var nxt = self.next(cur)
            if nxt == h:
                break
            cur = nxt
        return cur

    def prev_orbit_vertex(self, h: Halfedge) -> Halfedge:
        """Returns the halfedge before `h` in its face, found by walking around
        its tip.

        Args:
            h: A halfedge.

        Returns:
            The halfedge whose `next` is `h`.
        """
        var cur = self.twin(h)
        while True:
            var nxt = self.next(cur)
            if nxt == h:
                break
            cur = self.twin(nxt)
        return cur

    # --- Corners ---

    def halfedge(self, c: Corner) -> Halfedge:
        """Returns the halfedge leaving a corner's vertex in its face.

        Args:
            c: A corner.

        Returns:
            Its halfedge.
        """
        return self._halfedge_at(self._check(c))

    def vertex(self, c: Corner) -> Vertex:
        """Returns a corner's vertex.

        Args:
            c: A corner.

        Returns:
            Its vertex.
        """
        return self.vertex(self.halfedge(c))

    def face(self, c: Corner) -> Face:
        """Returns a corner's face.

        Args:
            c: A corner.

        Returns:
            Its face.
        """
        return self.face(self.halfedge(c))

    def is_dead(self, c: Corner) -> Bool:
        """Returns whether a corner was deleted.

        Args:
            c: A corner.

        Returns:
            True if its halfedge was.
        """
        return self.is_dead(self.halfedge(c))

    # --- Vertices ---

    @inline(.always)
    def halfedge(self, v: Vertex) -> Halfedge:
        """Returns a halfedge leaving `v`: for a boundary vertex, the interior
        one along the boundary (whose twin is exterior).

        Args:
            v: A vertex.

        Returns:
            An outgoing halfedge.
        """
        return self._halfedge_at(Int(self._v_halfedge_arr[self._check(v)]))

    def corner(self, v: Vertex) -> Corner:
        """Returns a corner at `v`: `halfedge(v)`'s.

        Args:
            v: A vertex.

        Returns:
            A corner.
        """
        return self.corner(self.halfedge(v))

    def is_dead(self, v: Vertex) -> Bool:
        """Returns whether `v` was deleted.

        Args:
            v: A vertex.

        Returns:
            True if it is no longer part of the mesh.
        """
        return Int(self._v_halfedge_arr[self._check(v)]) == INVALID_IND

    def is_boundary(self, v: Vertex) -> Bool:
        """Returns whether `v` is on the boundary.

        Args:
            v: A vertex.

        Returns:
            True if a boundary loop passes through it.
        """
        return not self.is_interior(self.twin(self.halfedge(v)))

    def is_manifold(self, v: Vertex) -> Bool:
        """Returns whether `v`'s neighborhood is a disk or half-disk: always, in
        a manifold mesh.

        Args:
            v: A vertex.

        Returns:
            True.
        """
        return True

    def degree(self, v: Vertex) -> Int:
        """Returns the number of edges at `v`.

        Args:
            v: A vertex.

        Returns:
            Its degree.
        """
        var k = 0
        for _ in self.adjacent_edges(v):
            k += 1
        return k

    def face_degree(self, v: Vertex) -> Int:
        """Returns the number of faces at `v` (one less than its degree on the
        boundary).

        Args:
            v: A vertex.

        Returns:
            Its face degree.
        """
        var k = 0
        for _ in self.adjacent_faces(v):
            k += 1
        return k

    def outgoing_halfedges(
        ref self, v: Vertex
    ) -> NavigationIterator[VertexOutgoingHalfedgeNavigator, origin_of(self)]:
        """Returns the halfedges leaving `v`, counterclockwise, from
        `halfedge(v)`.

        Args:
            v: A vertex.

        Returns:
            An iterator over the halfedges.
        """
        return NavigationIterator(
            Pointer(to=self), VertexOutgoingHalfedgeNavigator(self.halfedge(v))
        )

    def incoming_halfedges(
        ref self, v: Vertex
    ) -> NavigationIterator[VertexIncomingHalfedgeNavigator, origin_of(self)]:
        """Returns the halfedges arriving at `v`, from the one before
        `halfedge(v)` in its face.

        Args:
            v: A vertex.

        Returns:
            An iterator over the halfedges.
        """
        return NavigationIterator(
            Pointer(to=self),
            VertexIncomingHalfedgeNavigator(
                self.prev_orbit_face(self.halfedge(v))
            ),
        )

    def adjacent_vertices(
        ref self, v: Vertex
    ) -> NavigationIterator[VertexAdjacentVertexNavigator, origin_of(self)]:
        """Returns the neighbors of `v`, in the order of its outgoing halfedges.

        Args:
            v: A vertex.

        Returns:
            An iterator over the vertices.
        """
        return NavigationIterator(
            Pointer(to=self), VertexAdjacentVertexNavigator(self.halfedge(v))
        )

    def adjacent_corners(
        ref self, v: Vertex
    ) -> NavigationIterator[VertexAdjacentCornerNavigator, origin_of(self)]:
        """Returns the corners at `v`.

        Args:
            v: A vertex.

        Returns:
            An iterator over the corners.
        """
        return NavigationIterator(
            Pointer(to=self), VertexAdjacentCornerNavigator(self.halfedge(v))
        )

    def adjacent_edges(
        ref self, v: Vertex
    ) -> NavigationIterator[VertexAdjacentEdgeNavigator, origin_of(self)]:
        """Returns the edges at `v`.

        Args:
            v: A vertex.

        Returns:
            An iterator over the edges.
        """
        return NavigationIterator(
            Pointer(to=self), VertexAdjacentEdgeNavigator(self.halfedge(v))
        )

    def adjacent_faces(
        ref self, v: Vertex
    ) -> NavigationIterator[VertexAdjacentFaceNavigator, origin_of(self)]:
        """Returns the faces at `v`.

        Args:
            v: A vertex.

        Returns:
            An iterator over the faces.
        """
        return NavigationIterator(
            Pointer(to=self), VertexAdjacentFaceNavigator(self.halfedge(v))
        )

    # --- Edges ---

    @inline(.always)
    def halfedge(self, e: Edge) -> Halfedge:
        """Returns the edge's halfedge, `2e`: interior unless the edge is on the
        boundary with its face on the other side.

        Args:
            e: An edge.

        Returns:
            Its halfedge.
        """
        return self._halfedge_at(2 * self._check(e))

    def other_vertex(self, e: Edge, v: Vertex) -> Vertex:
        """Returns the end of `e` that is not `v`.

        Args:
            e: An edge.
            v: One of its ends.

        Returns:
            The other end (the tail of `halfedge(e)` if `v` is not an end).
        """
        var h = self.halfedge(e)
        if self.tail_vertex(h) == v:
            return self.tip_vertex(h)
        return self.tail_vertex(h)

    def first_vertex(self, e: Edge) -> Vertex:
        """Returns the tail of `halfedge(e)`.

        Args:
            e: An edge.

        Returns:
            Its first vertex.
        """
        return self.tail_vertex(self.halfedge(e))

    def second_vertex(self, e: Edge) -> Vertex:
        """Returns the tip of `halfedge(e)`.

        Args:
            e: An edge.

        Returns:
            Its second vertex.
        """
        return self.tip_vertex(self.halfedge(e))

    def adjacent_vertices(self, e: Edge) -> EdgeVertices:
        """Returns the two ends of `e`.

        Args:
            e: An edge.

        Returns:
            Its first and second vertices.
        """
        var h = self.halfedge(e)
        return EdgeVertices(self.tail_vertex(h), self.tip_vertex(h))

    def diamond_boundary(self, e: Edge) raises GeometryError -> DiamondBoundary:
        """Returns the four halfedges around the two triangles at `e`.

        Args:
            e: An interior edge between two triangles.

        Returns:
            `next(h)`, `next(next(h))`, `next(t)`, `next(next(t))`, for
            `h = halfedge(e)` and `t = twin(h)`.

        Raises:
            GeometryError: If `e` is on the boundary or a face beside it is not
                a triangle.
        """
        var h = self.halfedge(e)
        var hn = self.next(h)
        var hnn = self.next(hn)
        var ht = self.twin(h)
        var htn = self.next(ht)
        var htnn = self.next(htn)
        if not self.is_interior(ht):
            raise GeometryError(
                .unsupported,
                "cannot construct diamond_boundary() of boundary edge",
            )
        if self.next(hnn) != h or self.next(htnn) != ht:
            raise GeometryError(
                .unsupported,
                "cannot construct diamond_boundary() for non-triangular face",
            )
        return DiamondBoundary(hn, hnn, htn, htnn)

    def is_dead(self, e: Edge) -> Bool:
        """Returns whether `e` was deleted.

        Args:
            e: An edge.

        Returns:
            True if it is no longer part of the mesh.
        """
        return Int(self._he_next_arr[2 * self._check(e)]) == INVALID_IND

    def is_boundary(self, e: Edge) -> Bool:
        """Returns whether `e` is on the boundary.

        Args:
            e: An edge.

        Returns:
            True if one of its halfedges is in a boundary loop.
        """
        return not self.is_interior(self.twin(self.halfedge(e)))

    def is_manifold(self, e: Edge) -> Bool:
        """Returns whether at most two faces meet at `e`: always, in a manifold
        mesh.

        Args:
            e: An edge.

        Returns:
            True.
        """
        return True

    def is_oriented(self, e: Edge) -> Bool:
        """Returns whether the faces at `e` agree on its orientation: always, in
        a manifold mesh.

        Args:
            e: An edge.

        Returns:
            True.
        """
        return True

    def degree(self, e: Edge) -> Int:
        """Returns the number of faces at `e`.

        Args:
            e: An edge.

        Returns:
            2, or 1 on the boundary.
        """
        var k = 0
        for _ in self.adjacent_interior_halfedges(e):
            k += 1
        return k

    def adjacent_halfedges(
        ref self, e: Edge
    ) -> NavigationIterator[EdgeAdjacentHalfedgeNavigator, origin_of(self)]:
        """Returns the two halfedges of `e`, `halfedge(e)` first.

        Args:
            e: An edge.

        Returns:
            An iterator over the halfedges.
        """
        return NavigationIterator(
            Pointer(to=self), EdgeAdjacentHalfedgeNavigator(self.halfedge(e))
        )

    def adjacent_interior_halfedges(
        ref self, e: Edge
    ) -> NavigationIterator[
        EdgeAdjacentInteriorHalfedgeNavigator, origin_of(self)
    ]:
        """Returns the halfedges of `e` that are in faces.

        Args:
            e: An edge.

        Returns:
            An iterator over the halfedges.
        """
        return NavigationIterator(
            Pointer(to=self),
            EdgeAdjacentInteriorHalfedgeNavigator(self.halfedge(e)),
        )

    def adjacent_faces(
        ref self, e: Edge
    ) -> NavigationIterator[EdgeAdjacentFaceNavigator, origin_of(self)]:
        """Returns the faces at `e`.

        Args:
            e: An edge.

        Returns:
            An iterator over the faces.
        """
        return NavigationIterator(
            Pointer(to=self), EdgeAdjacentFaceNavigator(self.halfedge(e))
        )

    # --- Faces ---

    @inline(.always)
    def halfedge(self, f: Face) -> Halfedge:
        """Returns a halfedge of `f`.

        Args:
            f: A face (or a boundary loop's face).

        Returns:
            One of its halfedges.
        """
        return self._halfedge_at(Int(self._f_halfedge_arr[self._check(f)]))

    def as_boundary_loop(self, f: Face) -> BoundaryLoop:
        """Returns the boundary loop a boundary-loop face stands for.

        Args:
            f: A boundary loop's face.

        Returns:
            The boundary loop.

        Preconditions:
            `is_boundary_loop(f)` must be true.
        """
        debug_assert[assert_mode="safe"](
            self.is_boundary_loop(f),
            "expected a boundary loop's face in as_boundary_loop(), found",
            " a real face",
        )
        return BoundaryLoop(
            index=self._n_faces_capacity_count - 1 - self._check(f),
            tag=self._tag,
        )

    def is_dead(self, f: Face) -> Bool:
        """Returns whether `f` was deleted.

        Args:
            f: A face.

        Returns:
            True if it is no longer part of the mesh.
        """
        return Int(self._f_halfedge_arr[self._check(f)]) == INVALID_IND

    def is_boundary_loop(self, f: Face) -> Bool:
        """Returns whether `f` is a boundary loop's face rather than a real
        face.

        Args:
            f: A face.

        Returns:
            True for a boundary loop.
        """
        return self._face_is_boundary_loop(self._check(f))

    def is_triangle(self, f: Face) -> Bool:
        """Returns whether `f` has three sides.

        Args:
            f: A face.

        Returns:
            True for a triangle.
        """
        var h = self.halfedge(f)
        return h == self.next(self.next(self.next(h)))

    def degree(self, f: Face) -> Int:
        """Returns the number of sides of `f`.

        Args:
            f: A face.

        Returns:
            Its degree.
        """
        var k = 0
        for _ in self.adjacent_halfedges(f):
            k += 1
        return k

    def adjacent_halfedges(
        ref self, f: Face
    ) -> NavigationIterator[FaceAdjacentHalfedgeNavigator, origin_of(self)]:
        """Returns the halfedges around `f`, from `halfedge(f)`.

        Args:
            f: A face.

        Returns:
            An iterator over the halfedges.
        """
        return NavigationIterator(
            Pointer(to=self), FaceAdjacentHalfedgeNavigator(self.halfedge(f))
        )

    def adjacent_vertices(
        ref self, f: Face
    ) -> NavigationIterator[FaceAdjacentVertexNavigator, origin_of(self)]:
        """Returns the vertices around `f`, counterclockwise.

        Args:
            f: A face.

        Returns:
            An iterator over the vertices.
        """
        return NavigationIterator(
            Pointer(to=self), FaceAdjacentVertexNavigator(self.halfedge(f))
        )

    def adjacent_corners(
        ref self, f: Face
    ) -> NavigationIterator[FaceAdjacentCornerNavigator, origin_of(self)]:
        """Returns the corners of `f`.

        Args:
            f: A face.

        Returns:
            An iterator over the corners.
        """
        return NavigationIterator(
            Pointer(to=self), FaceAdjacentCornerNavigator(self.halfedge(f))
        )

    def adjacent_edges(
        ref self, f: Face
    ) -> NavigationIterator[FaceAdjacentEdgeNavigator, origin_of(self)]:
        """Returns the edges around `f`.

        Args:
            f: A face.

        Returns:
            An iterator over the edges.
        """
        return NavigationIterator(
            Pointer(to=self), FaceAdjacentEdgeNavigator(self.halfedge(f))
        )

    def adjacent_faces(
        ref self, f: Face
    ) -> NavigationIterator[FaceAdjacentFaceNavigator, origin_of(self)]:
        """Returns the faces across `f`'s edges (none across a boundary edge).

        Args:
            f: A face.

        Returns:
            An iterator over the faces.
        """
        var h = self.halfedge(f)
        return NavigationIterator(
            Pointer(to=self), FaceAdjacentFaceNavigator(h, h)
        )

    # --- Boundary loops ---

    def as_face(self, b: BoundaryLoop) -> Face:
        """Returns the face a boundary loop is stored as.

        Args:
            b: A boundary loop.

        Returns:
            Its face (`is_boundary_loop` of it is true).
        """
        return self._face_at(self._n_faces_capacity_count - 1 - self._check(b))

    def halfedge(self, b: BoundaryLoop) -> Halfedge:
        """Returns a halfedge of a boundary loop (exterior).

        Args:
            b: A boundary loop.

        Returns:
            One of its halfedges.
        """
        return self.halfedge(self.as_face(b))

    def is_dead(self, b: BoundaryLoop) -> Bool:
        """Returns whether a boundary loop was deleted.

        Args:
            b: A boundary loop.

        Returns:
            True if it is no longer part of the mesh.
        """
        return self.is_dead(self.as_face(b))

    def degree(self, b: BoundaryLoop) -> Int:
        """Returns the number of edges around a boundary loop.

        Args:
            b: A boundary loop.

        Returns:
            Its degree.
        """
        return self.degree(self.as_face(b))

    def adjacent_halfedges(
        ref self, b: BoundaryLoop
    ) -> NavigationIterator[FaceAdjacentHalfedgeNavigator, origin_of(self)]:
        """Returns the halfedges around a boundary loop.

        Args:
            b: A boundary loop.

        Returns:
            An iterator over the halfedges.
        """
        return NavigationIterator(
            Pointer(to=self), FaceAdjacentHalfedgeNavigator(self.halfedge(b))
        )

    def adjacent_vertices(
        ref self, b: BoundaryLoop
    ) -> NavigationIterator[FaceAdjacentVertexNavigator, origin_of(self)]:
        """Returns the vertices around a boundary loop.

        Args:
            b: A boundary loop.

        Returns:
            An iterator over the vertices.
        """
        return NavigationIterator(
            Pointer(to=self), FaceAdjacentVertexNavigator(self.halfedge(b))
        )

    def adjacent_edges(
        ref self, b: BoundaryLoop
    ) -> NavigationIterator[FaceAdjacentEdgeNavigator, origin_of(self)]:
        """Returns the edges around a boundary loop.

        Args:
            b: A boundary loop.

        Returns:
            An iterator over the edges.
        """
        return NavigationIterator(
            Pointer(to=self), FaceAdjacentEdgeNavigator(self.halfedge(b))
        )

    # --- Whole-mesh queries ---

    def has_boundary(self) -> Bool:
        """Returns whether the mesh has boundary (is not closed).

        Returns:
            True if it has a boundary loop.
        """
        return self._n_boundary_loops_count > 0

    def is_triangular(self) -> Bool:
        """Returns whether every face is a triangle (O(n)).

        Returns:
            True for a triangle mesh.
        """
        for f in self.faces():
            if not self.is_triangle(f):
                return False
        return True

    def is_manifold(self) -> Bool:
        """Returns whether the mesh is manifold: always, for this type.

        Returns:
            True.
        """
        return True

    def is_edge_manifold(self) -> Bool:
        """Returns whether every edge is manifold: always, for this type.

        Returns:
            True.
        """
        return True

    def is_oriented(self) -> Bool:
        """Returns whether the faces are consistently oriented: always, for this
        type.

        Returns:
            True.
        """
        return True

    def euler_characteristic(self) -> Int:
        """Returns `V - E + F`, counting boundary loops as faces.

        Returns:
            The Euler characteristic (2 for a sphere).
        """
        return (
            self.n_vertices()
            - self.n_edges()
            + self.n_faces()
            + self.n_boundary_loops()
        )

    def genus(self) -> Int:
        """Returns the genus, `(2 - b - chi) / 2` with `b` boundary loops
        (rounded toward zero, as geometry-central's `int` division does;
        meaningful for a connected mesh).

        Returns:
            The genus (1 for a torus).
        """
        return _c_div2(
            2 - self.n_boundary_loops() - self.euler_characteristic()
        )

    def n_connected_components(self) -> Int:
        """Returns the number of connected components (O(n)).

        Returns:
            The count.
        """
        var vertex_index = self.get_vertex_indices()
        var sets = DisjointSets(self.n_vertices())
        for e in self.edges():
            var h = self.halfedge(e)
            sets.merge(
                vertex_index[self.vertex(h)],
                vertex_index[self.vertex(self.twin(h))],
            )
        var root_seen = List[Bool](length=self.n_vertices() + 1, fill=False)
        var n = 0
        for i in range(self.n_vertices()):
            var r = sets.find(i)
            if not root_seen[r]:
                root_seen[r] = True
                n += 1
        return n

    def connecting_edge(self, a: Vertex, b: Vertex) -> Edge:
        """Returns the edge between two vertices.

        Args:
            a: A vertex.
            b: Another vertex.

        Returns:
            The edge from `a` to `b`, or the null `Edge()` if there is none.
        """
        for e in self.adjacent_edges(a):
            if self.other_vertex(e, a) == b:
                return e
        return Edge()

    def get_vertex_indices(self) -> VertexData[Int]:
        """Returns a dense numbering of the vertices, in index order (their
        indices, when the mesh is compressed).

        Returns:
            Each vertex's number.
        """
        var out = VertexData[Int](self, INVALID_IND)
        var i = 0
        for v in self.vertices():
            out[v] = i
            i += 1
        return out^

    def get_interior_vertex_indices(self) -> VertexData[Int]:
        """Returns a dense numbering of the interior vertices, in index order.

        Returns:
            Each interior vertex's number, and `INVALID_IND` for boundary
            vertices.
        """
        var out = VertexData[Int](self, INVALID_IND)
        var i = 0
        for v in self.vertices():
            if not self.is_boundary(v):
                out[v] = i
                i += 1
        return out^

    def get_halfedge_indices(self) -> HalfedgeData[Int]:
        """Returns a dense numbering of the halfedges, in index order.

        Returns:
            Each halfedge's number.
        """
        var out = HalfedgeData[Int](self, INVALID_IND)
        var i = 0
        for h in self.halfedges():
            out[h] = i
            i += 1
        return out^

    def get_corner_indices(self) -> CornerData[Int]:
        """Returns a dense numbering of the corners, in index order.

        Returns:
            Each corner's number.
        """
        var out = CornerData[Int](self, INVALID_IND)
        var i = 0
        for c in self.corners():
            out[c] = i
            i += 1
        return out^

    def get_edge_indices(self) -> EdgeData[Int]:
        """Returns a dense numbering of the edges, in index order.

        Returns:
            Each edge's number.
        """
        var out = EdgeData[Int](self, INVALID_IND)
        var i = 0
        for e in self.edges():
            out[e] = i
            i += 1
        return out^

    def get_face_indices(self) -> FaceData[Int]:
        """Returns a dense numbering of the faces, in index order.

        Returns:
            Each face's number.
        """
        var out = FaceData[Int](self, INVALID_IND)
        var i = 0
        for f in self.faces():
            out[f] = i
            i += 1
        return out^

    def get_boundary_loop_indices(self) -> BoundaryLoopData[Int]:
        """Returns a dense numbering of the boundary loops, in index order.

        Returns:
            Each boundary loop's number.
        """
        var out = BoundaryLoopData[Int](self, INVALID_IND)
        var i = 0
        for b in self.boundary_loops():
            out[b] = i
            i += 1
        return out^

    def get_vertex_boundary_status(self) -> VertexData[Bool]:
        """Returns which vertices are on the boundary.

        Returns:
            `is_boundary(v)` for each vertex.
        """
        var out = VertexData[Bool](self, False)
        for v in self.vertices():
            out[v] = self.is_boundary(v)
        return out^

    def get_face_vertex_list(self) -> List[List[Int]]:
        """Returns the faces as lists of vertex numbers (`get_vertex_indices`),
        the input format of the constructor.

        Returns:
            Each face's vertices, counterclockwise from its halfedge's
            tail.
        """
        var vertex_index = self.get_vertex_indices()
        var out = List[List[Int]](capacity=self.n_faces())
        for f in self.faces():
            var face = List[Int]()
            for v in self.adjacent_vertices(f):
                face.append(vertex_index[v])
            out.append(face^)
        return out^

    def print_statistics(self):
        """Prints the element counts, as geometry-central does."""
        print("Halfedge mesh with: ")
        print("    # verts =  ", self.n_vertices(), sep="")
        print("    # edges =  ", self.n_edges(), sep="")
        print("    # faces =  ", self.n_faces(), sep="")
        print(
            "    # halfedges =  ",
            self.n_halfedges(),
            "  (",
            self.n_interior_halfedges(),
            " interior, ",
            self.n_exterior_halfedges(),
            " exterior)",
            sep="",
        )
        print(
            "      and ",
            self.n_boundary_loops(),
            " boundary components. ",
            sep="",
        )

    # --- Mutation ---

    def flip(mut self, e: Edge, prevent_self_edges: Bool = True) -> Bool:
        """Flips an edge between two triangles: it then joins the two
        vertices opposite it.

        Its halfedges are kept (rotated), so `e` stays valid.

        Args:
            e: The edge.
            prevent_self_edges: Whether to refuse when the opposite vertices
                are already joined by an edge, which the flip would duplicate
                (defaults to True).

        Returns:
            Whether the edge was flipped: false on the boundary, beside a
            face that is not a triangle, at a vertex of degree one, or (with
            `prevent_self_edges`) when the new edge would duplicate one.
        """
        if self.is_boundary(e):
            return False
        var ha1 = self.halfedge(e)
        var ha2 = self.next(ha1)
        var ha3 = self.next(ha2)
        if self.next(ha3) != ha1:
            return False  # not a triangle
        var hb1 = self.twin(ha1)
        var hb2 = self.next(hb1)
        var hb3 = self.next(hb2)
        if self.next(hb3) != hb1:
            return False  # not a triangle
        if ha2 == hb1 or hb2 == ha1:
            return False  # incident on a degree-one vertex

        var va = self.vertex(ha1)
        var vb = self.vertex(hb1)
        var vc = self.vertex(ha3)
        var vd = self.vertex(hb3)
        if prevent_self_edges:
            for v in self.adjacent_vertices(vc):
                if v == vd:
                    return False
        var fa = self.face(ha1)
        var fb = self.face(hb1)

        if self.halfedge(va) == ha1:
            self._set_halfedge(va, hb2)
        if self.halfedge(vb) == hb1:
            self._set_halfedge(vb, ha2)
        self._set_halfedge(fa, ha1)
        self._set_halfedge(fb, hb1)
        self._set_next(ha1, hb3)
        self._set_next(hb3, ha2)
        self._set_next(ha2, ha1)
        self._set_next(hb1, ha3)
        self._set_next(ha3, hb2)
        self._set_next(hb2, hb1)
        self._set_vertex(ha1, vc)
        self._set_vertex(hb1, vd)
        self._set_face(ha3, fb)
        self._set_face(hb3, fa)
        self._modification_tick += 1
        return True

    def insert_vertex_along_edge(
        mut self, e: Edge
    ) raises GeometryError -> Halfedge:
        """Adds a vertex in the middle of an edge, raising the degree of
        the faces beside it.

        The edge becomes the half from the new vertex to its old second
        vertex; the other half is a new edge.

        Args:
            e: The edge.

        Returns:
            `halfedge(e)`, which now leaves the new vertex.

        Raises:
            GeometryError: If the mesh would outgrow `MESH_INDEX`.
        """
        var is_boundary = self.is_boundary(e)
        var new_v = self._new_vertex()
        var he_a_new = self._new_edge_triple(is_boundary)
        var he_b_new = self.twin(he_a_new)

        var he_a_center = self.halfedge(e)
        var he_b_center = self.twin(he_a_center)
        var he_b_next = self.next(he_b_center)
        var he_a_prev = self.prev_orbit_face(he_a_center)
        var f_a = self.face(he_a_center)
        var f_b = self.face(he_b_center)
        var old_v_bottom = self.vertex(he_a_center)

        self._set_halfedge(new_v, he_a_center)
        self._set_next(he_a_new, he_a_center)
        self._set_vertex(he_a_new, old_v_bottom)
        self._set_face(he_a_new, f_a)
        self._set_next(he_b_new, he_b_next)
        self._set_vertex(he_b_new, new_v)
        self._set_face(he_b_new, f_b)
        self._set_next(he_b_center, he_b_new)
        self._set_next(he_a_prev, he_a_new)
        self._set_vertex(he_a_center, new_v)
        # only if we broke it, to keep the boundary convention
        if self.halfedge(old_v_bottom) == he_a_center:
            self._set_halfedge(old_v_bottom, he_a_new)
        self._modification_tick += 1
        return he_a_center

    def split_edge_triangular(
        mut self, e: Edge
    ) raises GeometryError -> Halfedge:
        """Splits an edge at a new vertex, and each triangle beside it into
        two.

        Args:
            e: An edge whose faces are triangles.

        Returns:
            The halfedge leaving the new vertex along the old edge, in the
            direction of `halfedge(e)`.

        Raises:
            GeometryError: If a face beside `e` is not a triangle, or the mesh
                would outgrow `MESH_INDEX`.
        """
        if not self.is_triangle(self.face(self.halfedge(e))):
            raise GeometryError(
                .unsupported, "split_edge_triangular: requires triangular faces"
            )
        if not self.is_boundary(e) and not self.is_triangle(
            self.face(self.twin(self.halfedge(e)))
        ):
            raise GeometryError(
                .unsupported, "split_edge_triangular: requires triangular faces"
            )
        var he = self.insert_vertex_along_edge(e)
        _ = self.connect_vertices(he, self.next(self.next(he)))
        if self.is_interior(self.twin(he)):
            var he_first = self.next(self.twin(he))
            _ = self.connect_vertices(he_first, self.next(self.next(he_first)))
        self._modification_tick += 1
        return he

    def connect_vertices(
        mut self, he_a: Halfedge, he_b: Halfedge
    ) raises GeometryError -> Halfedge:
        """Splits a face in two with a new edge from `vertex(he_a)` to
        `vertex(he_b)`.

        Args:
            he_a: A halfedge of the face.
            he_b: Another, not next to `he_a`.

        Returns:
            The new halfedge leaving `vertex(he_a)`; its twin's face is the
            new face (the one containing `he_a`).

        Raises:
            GeometryError: If the halfedges are in different faces or a boundary
                loop, are the same or adjacent, or the mesh would outgrow
                `MESH_INDEX`.
        """
        var he_a_prev = self.prev_orbit_vertex(he_a)
        var he_b_prev = self.prev_orbit_vertex(he_b)
        var v_a = self.vertex(he_a)
        var v_b = self.vertex(he_b)
        var f_a = self.face(he_a)
        if f_a != self.face(he_b):
            raise GeometryError(
                .unsupported, "connect_vertices: must lie in same face"
            )
        if self.is_boundary_loop(f_a):
            raise GeometryError(
                .unsupported,
                "connect_vertices: must lie in a face, not a boundary",
            )
        if he_a == he_b_prev or he_a_prev == he_b:
            raise GeometryError(
                .unsupported, "connect_vertices: must not be adjacent"
            )
        if he_a == he_b:
            raise GeometryError(
                .unsupported,
                "connect_vertices: cannot connect vertex to itself inside face",
            )

        var he_a_new = self._new_edge_triple(False)
        var he_b_new = self.twin(he_a_new)
        var f_b = self._new_face()

        self._set_halfedge(f_a, he_a_new)
        self._set_halfedge(f_b, he_b_new)
        self._set_next(he_a_new, he_b)
        self._set_vertex(he_a_new, v_a)
        self._set_face(he_a_new, f_a)
        self._set_next(he_b_new, he_a)
        self._set_vertex(he_b_new, v_b)
        self._set_face(he_b_new, f_b)
        self._set_next(he_a_prev, he_a_new)
        self._set_next(he_b_prev, he_b_new)
        var cur = he_a
        while cur != he_b_new:
            self._set_face(cur, f_b)
            cur = self.next(cur)
        self._modification_tick += 1
        return he_a_new

    def separate_edge(mut self, e: Edge) raises GeometryError -> SeparatedEdge:
        """Cuts the mesh along an interior edge, leaving two boundary edges
        where it was: a new boundary loop if neither end is on the
        boundary, or a new copy of the boundary end if one is.

        If both ends are on the boundary, each is split in two, and the
        cut joins their boundary loops into one (if they differ) or splits
        their loop in two (if it is the same; the surface may fall into two
        components). The new copy of an end takes the side of its fan
        holding the edge's halfedge leaving it: `halfedge(e)`'s side at its
        tail, its twin's at its tip.

        Args:
            e: An edge not on the boundary.

        Returns:
            The halfedges along the cut, where `halfedge(e)` and its twin
            were (each interior, with an exterior twin).

        Raises:
            GeometryError: If `e` is on the boundary, or a loop (its ends the
                same vertex) at a boundary vertex, or the mesh would outgrow
                `MESH_INDEX`.
        """
        if self.is_boundary(e):
            raise GeometryError(
                .unsupported, "separate_edge: tried to separate boundary edge"
            )
        var he = self.halfedge(e)
        var v_a = self.vertex(he)
        var v_a_boundary = self.is_boundary(v_a)
        var v_b = self.vertex(self.twin(he))
        var v_b_boundary = self.is_boundary(v_b)
        if v_a_boundary and v_b_boundary:
            if v_a == v_b:
                raise GeometryError(
                    .unsupported,
                    "separate_edge: the edge is a loop at a boundary vertex",
                )
            return self._separate_between_boundaries(he)
        # swap so that vertex(he) is the boundary one, if one is
        var swap_ab = False
        if v_b_boundary and not v_a_boundary:
            swap_ab = True
            he = self.twin(he)
            swap(v_a, v_b)
            swap(v_a_boundary, v_b_boundary)

        var he_t = self.twin(he)
        var he_t_next = self.next(he_t)
        var he_t_prev = self.prev_orbit_face(he_t)
        var f_b = self.face(he_t)

        if not v_a_boundary:
            # == A new two-sided boundary loop
            var he_n1 = self._new_edge_triple(True)
            var he_n2 = self.twin(he_n1)
            var bl = self._new_boundary_loop()
            # he_t moves from a face to the boundary loop
            self._n_interior_halfedges_count -= 1

            self._set_next(he_t, he_n2)
            self._set_next(he_n2, he_t)
            self._set_next(he_n1, he_t_next)
            self._set_next(he_t_prev, he_n1)
            self._set_vertex(he_n1, v_b)
            self._set_vertex(he_n2, v_a)
            self._set_face(he_t, bl)
            self._set_face(he_n1, f_b)
            self._set_face(he_n2, bl)
            self._set_halfedge(f_b, he_n1)
            self._set_halfedge(bl, he_t)
            self._set_halfedge(v_a, he)
            self._set_halfedge(v_b, he_n1)
            self._modification_tick += 1
            return SeparatedEdge(he, he_n1)

        # == v_a on the boundary: a new copy of it, on its boundary loop
        var he_b = self.twin(self.halfedge(v_a))
        var he_bn = self.next(he_b)
        var bl_face = self.face(he_b)

        var he_n1 = self._new_edge_triple(True)
        var he_n2 = self.twin(he_n1)
        var v_n = self._new_vertex()
        self._n_interior_halfedges_count -= 1  # he_t joins the boundary

        self._set_next(he_t, he_bn)
        self._set_next(he_n2, he_t)
        self._set_next(he_n1, he_t_next)
        self._set_next(he_t_prev, he_n1)
        self._set_next(he_b, he_n2)
        self._set_vertex(he_n1, v_b)
        self._set_vertex(he_n2, v_a)
        var cur = he
        while True:  # the halfedges leaving the new vertex
            self._set_vertex(cur, v_n)
            # geometry-central steps by next(next(cur)), for triangles
            cur = self.twin(self.prev_orbit_face(cur))
            if cur == he_bn:
                break
        self._set_vertex(cur, v_n)
        self._set_face(he_t, bl_face)
        self._set_face(he_n1, f_b)
        self._set_face(he_n2, bl_face)
        self._set_halfedge(f_b, he_n1)
        self._set_halfedge(v_b, he_n1)
        self._set_halfedge(v_n, he)
        _ = self._ensure_edge_has_interior_halfedge(self.edge(he))

        var first = self.halfedge(self.edge(he))
        var second = he_n1
        if swap_ab:
            swap(first, second)
        self._modification_tick += 1
        return SeparatedEdge(first, second)

    def switch_halfedge_sides(mut self, e: Edge) -> Halfedge:
        """Mirrors an edge: its two halfedges trade places (faces, ends,
        and neighbors), so `halfedge(e)` lies on the other side.

        Args:
            e: The edge.

        Returns:
            `halfedge(e)`.
        """
        var he = self.halfedge(e)
        var he_n = self.next(he)
        var he_p = self.prev_orbit_vertex(he)
        var he_t = self.twin(he)
        var he_tn = self.next(he_t)
        var he_tp = self.prev_orbit_vertex(he_t)
        var f_a = self.face(he)  # might be a boundary loop
        var f_b = self.face(he_t)  # might be a boundary loop
        var v_a = self.vertex(he)
        var v_b = self.vertex(he_t)

        self._set_next(he, he_tn)
        self._set_next(he_tp, he)
        self._set_next(he_t, he_n)
        self._set_next(he_p, he_t)
        self._set_face(he, f_b)
        self._set_face(he_t, f_a)
        self._set_vertex(he, v_b)
        self._set_vertex(he_t, v_a)
        self._set_halfedge(f_b, he)
        self._set_halfedge(f_a, he_t)
        if self.is_boundary_loop(f_a) or self.halfedge(v_b) == he_t:
            self._set_halfedge(v_b, he)
        if self.is_boundary_loop(f_b) or self.halfedge(v_a) == he:
            self._set_halfedge(v_a, he_t)
        self._modification_tick += 1
        return self.halfedge(e)

    def insert_vertex(mut self, f: Face) raises GeometryError -> Vertex:
        """Adds a vertex inside a face and joins it to each corner, making
        a fan of triangles (the first reuses `f`).

        Args:
            f: A face.

        Returns:
            The new vertex.

        Raises:
            GeometryError: If `f` is a boundary loop, or the mesh would outgrow
                `MESH_INDEX`.
        """
        if self.is_boundary_loop(f):
            raise GeometryError(
                .unsupported, "insert_vertex: cannot insert in a boundary loop"
            )
        var center = self._new_vertex()
        var d = self.degree(f)

        # all the new elements first, then hook them up
        var inner_faces = List[Face](capacity=d)
        var leading = List[Halfedge](length=d, fill=Halfedge())
        var trailing = List[Halfedge](length=d, fill=Halfedge())
        for i in range(d):
            if i == 0:
                inner_faces.append(f)
            else:
                inner_faces.append(self._new_face())
            var new_he = self._new_edge_triple(False)
            leading[i] = new_he  # points toward the center
            trailing[(i + 1) % d] = self.twin(new_he)
        # before pointers start breaking
        var sides = List[Halfedge](capacity=d)
        for h in self.adjacent_halfedges(f):
            sides.append(h)

        for i in range(d):
            var fi = inner_faces[i]
            var lead = leading[i]
            var trail = trailing[i]
            var side = sides[i]
            self._set_halfedge(fi, side)
            self._set_next(lead, trail)
            self._set_vertex(lead, self.vertex(self.next(side)))
            self._set_face(lead, fi)
            self._set_next(trail, side)
            self._set_vertex(trail, center)
            self._set_face(trail, fi)
            self._set_next(side, lead)
            self._set_face(side, fi)
        self._set_halfedge(center, trailing[0])
        self._modification_tick += 1
        return center

    def collapse_edge_triangular(
        mut self, e: Edge
    ) raises GeometryError -> Vertex:
        """Collapses an edge between triangles to a point, removing the
        triangles beside it.

        One end survives; it does not move (positions are the caller's to
        update).

        Args:
            e: An edge whose faces are triangles.

        A boundary edge whose interior halfedge leaves an ear (a boundary
        vertex with one triangle) removes the ear, its triangle, and its
        other edge; the triangle's third edge becomes a boundary edge.

        Returns:
            The surviving vertex, or the null `Vertex()` if the collapse
            would make the mesh nonmanifold (a "pinch": the ends share a
            neighbor other than across the triangles at `e`, or a boundary
            edge whose other side is a lone triangle), or both ends of an
            interior edge are on the boundary.

        Raises:
            GeometryError: If a face beside `e` is not a triangle, or the vertex
                to remove is interior with degree less than 3.
        """
        if not self.is_triangle(self.face(self.halfedge(e))):
            raise GeometryError(
                .unsupported,
                "collapse_edge_triangular: neighborhood must be triangular",
            )
        if not self.is_boundary(e) and not self.is_triangle(
            self.face(self.twin(self.halfedge(e)))
        ):
            raise GeometryError(
                .unsupported,
                "collapse_edge_triangular: neighborhood must be triangular",
            )

        if self.is_boundary(e):
            var he_a0 = self.halfedge(e)
            var edge = e
            if self.degree(self.vertex(he_a0)) == 2:
                # the tail is an ear (one triangle): remove it, the tip
                # surviving (geometry-central collapses the triangle's
                # third edge instead, removing its third vertex)
                return self._remove_ear(he_a0)
            # part of a 'pinch' triangle?
            if self.next(self.next(self.next(self.twin(he_a0)))) == self.twin(
                he_a0
            ):
                return Vertex()
            if self._collapse_pinches(he_a0):
                return Vertex()

            var he_a1 = self.next(he_a0)
            var he_a2 = self.next(he_a1)
            var he_c2 = self.twin(he_a2)
            var he_c0 = self.next(he_c2)
            var he_c1 = self.next(he_c0)
            var f_a = self.face(he_a0)
            var f_c = self.face(he_c0)
            var v_a = self.vertex(he_a0)
            var v_b = self.vertex(he_a1)
            var v_c = self.vertex(he_c0)

            var he_b0 = self.twin(he_a0)
            var he_b0_prev = Halfedge()
            for h in self.incoming_halfedges(v_b):
                if not self.is_interior(h):
                    he_b0_prev = h
                    break
            var he_b0_next = self.next(he_b0)
            var f_b = self.face(he_b0)  # the boundary loop

            var reassign = List[Halfedge]()
            for h in self.outgoing_halfedges(v_a):
                reassign.append(h)
            for h in reassign:
                self._set_vertex(h, v_b)
            self._set_next(he_c1, he_a1)
            self._set_next(he_a1, he_c0)
            self._set_next(he_b0_prev, he_b0_next)
            self._set_face(he_a1, f_c)
            if not self.is_boundary(v_c):
                self._set_halfedge(v_c, he_c0)
            self._set_halfedge(f_c, he_c0)
            self._set_halfedge(f_b, he_b0_next)

            self._delete_edge_bundle(edge)
            self._delete_edge_bundle(self.edge(he_a2))
            self._delete_vertex(v_a)
            self._delete_face(f_a)
            return v_b

        var he_a0 = self.halfedge(e)
        if self.is_boundary(self.vertex(he_a0)) and self.is_boundary(
            self.vertex(self.twin(he_a0))
        ):
            return Vertex()
        if self.is_boundary(self.vertex(he_a0)):
            he_a0 = self.twin(he_a0)
        if self._collapse_pinches(he_a0):
            return Vertex()

        var degree = self.degree(self.vertex(he_a0))
        if degree < 3:
            raise GeometryError(
                .unsupported,
                (
                    "collapse_edge_triangular: collapsing interior vertices"
                    " with degree < 3 is not supported"
                ),
            )
        var he_a1 = self.next(he_a0)
        var he_a2 = self.next(he_a1)
        var he_b0 = self.twin(he_a0)
        var he_b1 = self.next(he_b0)
        var he_b2 = self.next(he_b1)
        var he_c2 = self.twin(he_a2)
        var he_c0 = self.next(he_c2)
        var he_c1 = self.next(he_c0)
        var f_a = self.face(he_a0)
        var f_b = self.face(he_b0)
        var f_c = self.face(he_c0)
        var v_a = self.vertex(he_a0)
        var v_b = self.vertex(he_b0)
        var v_c = self.vertex(he_c0)

        if degree > 3:
            var he_d1 = self.twin(he_b1)
            var he_d2 = self.next(he_d1)
            var he_d0 = self.next(he_d2)
            var f_d = self.face(he_d0)
            var v_d = self.vertex(he_d1)

            var reassign = List[Halfedge]()
            for h in self.outgoing_halfedges(v_a):
                reassign.append(h)
            for h in reassign:
                self._set_vertex(h, v_b)
            self._set_next(he_d0, he_b2)
            self._set_next(he_b2, he_d2)
            self._set_next(he_c1, he_a1)
            self._set_next(he_a1, he_c0)
            self._set_face(he_b2, f_d)
            self._set_face(he_a1, f_c)
            self._set_halfedge(f_c, he_c0)
            self._set_halfedge(f_d, he_d0)
            # a boundary vertex keeps its boundary halfedge
            if not self.is_boundary(v_b):
                self._set_halfedge(v_b, he_a1)
            if not self.is_boundary(v_c):
                self._set_halfedge(v_c, he_c0)
            if not self.is_boundary(v_d):
                self._set_halfedge(v_d, he_b2)
        else:
            # degree 3: the three triangles at v_a merge into one
            var v_d = self.vertex(he_c1)
            self._set_next(he_a1, he_c0)
            self._set_next(he_c0, he_b2)
            self._set_next(he_b2, he_a1)
            self._set_face(he_b2, f_c)
            self._set_face(he_a1, f_c)
            self._set_halfedge(f_c, he_c0)
            if not self.is_boundary(v_b):
                self._set_halfedge(v_b, he_a1)
            if not self.is_boundary(v_c):
                self._set_halfedge(v_c, he_c0)
            if not self.is_boundary(v_d):
                self._set_halfedge(v_d, he_b2)

        self._delete_edge_bundle(self.edge(he_a0))
        self._delete_edge_bundle(self.edge(he_b1))
        self._delete_edge_bundle(self.edge(he_a2))
        self._delete_vertex(v_a)
        self._delete_face(f_a)
        self._delete_face(f_b)
        return v_b

    def _separate_between_boundaries(
        mut self, he: Halfedge
    ) raises GeometryError -> SeparatedEdge:
        """Cuts the mesh along an interior edge with both ends on the
        boundary (geometry-central's unimplemented cases): see
        `separate_edge`."""
        var he_t = self.twin(he)
        var v_a = self.vertex(he)
        var v_b = self.vertex(he_t)
        var same_loop = self.face(self.twin(self.halfedge(v_a))) == self.face(
            self.twin(self.halfedge(v_b))
        )
        # a new loop first: growing the face storage moves the loops
        var new_loop = Face()
        if same_loop:
            new_loop = self._new_boundary_loop()
        var f_b = self.face(he_t)
        var he_t_next = self.next(he_t)
        var he_t_prev = self.prev_orbit_face(he_t)
        var in_a = self.twin(self.halfedge(v_a))  # exterior, into v_a
        var out_a = self.next(in_a)  # exterior, out of v_a
        var in_b = self.twin(self.halfedge(v_b))
        var out_b = self.next(in_b)
        var loop_a = self.face(in_a)
        var loop_b = self.face(in_b)
        # the halfedges leaving each new copy, gathered before any change:
        # at v_a, he and its side of the fan to the boundary; at v_b, the
        # side of he_t (which itself goes to the other side)
        var fan_a = List[Halfedge]()
        var cur = he
        while True:
            fan_a.append(cur)
            if cur == out_a:
                break
            cur = self.twin(self.prev_orbit_face(cur))
        var fan_b = List[Halfedge]()
        cur = he_t
        while cur != out_b:
            cur = self.twin(self.prev_orbit_face(cur))
            fan_b.append(cur)

        var he_n1 = self._new_edge_triple(True)
        var he_n2 = self.twin(he_n1)
        var v_na = self._new_vertex()
        var v_nb = self._new_vertex()
        self._n_interior_halfedges_count -= 1  # he_t joins the boundary

        # he_n1 takes he_t's place in f_b
        self._set_next(he_t_prev, he_n1)
        self._set_next(he_n1, he_t_next)
        self._set_face(he_n1, f_b)
        self._set_halfedge(f_b, he_n1)
        # the boundary runs in_a, he_n2, out_b ... in_b, he_t, out_a
        self._set_next(in_a, he_n2)
        self._set_next(he_n2, out_b)
        self._set_next(in_b, he_t)
        self._set_next(he_t, out_a)
        for h in fan_a:
            self._set_vertex(h, v_na)
        for h in fan_b:
            self._set_vertex(h, v_nb)
        self._set_vertex(he_n1, v_nb)
        self._set_vertex(he_n2, v_a)
        self._set_halfedge(v_na, he)
        self._set_halfedge(v_nb, he_n1)

        if same_loop:
            # two loops: loop_a keeps the one through he_n2
            self._set_loop(he_n2, loop_a)
            self._set_loop(he_t, new_loop)
        else:
            # one loop, loop_a; loop_b is deleted
            self._set_loop(he_t, loop_a)
            self._f_halfedge_arr[loop_b.index()] = _Index(INVALID_IND)
            self._n_boundary_loops_count -= 1
            self._is_compressed = False
        _ = self._ensure_edge_has_interior_halfedge(self.edge(he))
        _ = self._ensure_edge_has_interior_halfedge(self.edge(he_n1))
        self._modification_tick += 1
        return SeparatedEdge(self.halfedge(self.edge(he)), he_n1)

    def _set_loop(mut self, start: Halfedge, loop: Face):
        """Sets the face of every halfedge in `start`'s orbit to `loop`, and
        `loop`'s halfedge to `start`."""
        var cur = start
        while True:
            self._set_face(cur, loop)
            cur = self.next(cur)
            if cur == start:
                break
        self._set_halfedge(loop, start)

    def _remove_ear(mut self, he_a0: Halfedge) -> Vertex:
        """Collapses a boundary edge whose interior halfedge's tail is an
        ear (a boundary vertex with one triangle): removes the tail, its
        triangle, and its two edges; the triangle's third edge becomes a
        boundary edge. Returns the tip, or `Vertex()` for a lone
        triangle."""
        var he_a1 = self.next(he_a0)
        var he_a2 = self.next(he_a1)
        if self.is_boundary(self.edge(he_a1)):
            return Vertex()
        var v_a = self.vertex(he_a0)
        var v_b = self.vertex(he_a1)
        var v_c = self.vertex(he_a2)
        var f_a = self.face(he_a0)
        var ext_ab = self.twin(he_a0)  # v_b -> v_a
        var ext_ca = self.twin(he_a2)  # v_a -> v_c
        var loop = self.face(ext_ab)
        var before = self.prev_orbit_face(ext_ab)
        var after = self.next(ext_ca)
        self._set_next(before, he_a1)
        self._set_next(he_a1, after)
        self._set_face(he_a1, loop)
        self._n_interior_halfedges_count -= 1
        self._set_halfedge(loop, he_a1)
        self._set_halfedge(v_c, self.twin(he_a1))
        self._delete_edge_bundle(self.edge(he_a0))
        self._delete_edge_bundle(self.edge(he_a2))
        self._delete_vertex(v_a)
        self._delete_face(f_a)
        self._ensure_vertex_has_boundary_halfedge(v_b)
        _ = self._ensure_edge_has_interior_halfedge(self.edge(he_a1))
        return v_b

    def remove_edge(mut self, e: Edge) raises GeometryError -> Face:
        """Removes an interior edge, merging the two faces beside it.

        Args:
            e: An edge not on the boundary.

        Returns:
            The merged face (the one `halfedge(e)` was in), or the null
            `Face()` if `e` has the same face on both sides or appears
            twice around them.

        Raises:
            GeometryError: If `e` is on the boundary (not implemented, as in
                geometry-central).
        """
        if self.is_boundary(e):
            raise GeometryError(
                .unsupported, "remove_edge: not implemented for a boundary edge"
            )
        var to_remove = List[Halfedge]()
        to_remove.append(self.halfedge(e))
        to_remove.append(self.twin(self.halfedge(e)))
        var ring = List[Halfedge]()
        for start in to_remove:
            var h = self.next(start)
            while h != start:
                # the ring must not contain e again
                if self.edge(h) == e:
                    return Face()
                ring.append(h)
                h = self.next(h)
        if self.face(to_remove[0]) == self.face(to_remove[1]):
            return Face()
        var keep = self.face(to_remove[0])

        var src = self.vertex(self.halfedge(e))
        var dst = self.vertex(self.twin(self.halfedge(e)))
        var alt_src = self.next(self.twin(self.halfedge(e)))
        var alt_dst = self.next(self.halfedge(e))
        var n = len(ring)
        for i in range(n):
            self._set_next(ring[i], ring[(i + 1) % n])
            self._set_face(ring[i], keep)
        # only if needed, to keep boundary halfedges
        if self.edge(self.halfedge(src)) == e:
            self._set_halfedge(src, alt_src)
        if self.edge(self.halfedge(dst)) == e:
            self._set_halfedge(dst, alt_dst)
        self._set_halfedge(keep, ring[0])

        self._delete_face(self.face(to_remove[1]))
        self._delete_edge_bundle(e)
        self._modification_tick += 1
        return keep

    def remove_face_along_boundary(
        mut self, f: Face
    ) raises GeometryError -> Bool:
        """Removes a face with exactly one boundary edge, which joins the
        boundary loop.

        Args:
            f: A face on the boundary.

        Returns:
            Whether the face was removed: false if a vertex not on its
            boundary edge is on the boundary too, or if it has
            more than one boundary edge (an "ear" or a lone face; not
            implemented, as in geometry-central).

        Raises:
            GeometryError: If `f` has no boundary edge.
        """
        var he_b = Halfedge()
        var b_count = 0
        for h in self.adjacent_halfedges(f):
            if not self.is_interior(self.twin(h)):
                b_count += 1
                he_b = h
        if b_count == 0:
            raise GeometryError(
                .unsupported,
                "remove_face_along_boundary: called on non-boundary face",
            )
        if b_count > 1:
            return False

        var he_b_next = self.next(he_b)
        var he_b_prev = self.prev_orbit_face(he_b)
        var he_t = self.twin(he_b)
        var he_t_next = self.next(he_t)
        var he_t_prev = self.prev_orbit_vertex(he_t)
        var b_loop = self.face(he_t)
        # the vertices not on the boundary edge must be interior, or they
        # would become hourglasses (geometry-central checks only the tail
        # of he_b_prev, which is all of them in a triangle)
        var middle = List[Vertex]()
        var h = self.next(he_b_next)
        while h != he_b:
            middle.append(self.vertex(h))
            h = self.next(h)
        for v in middle:
            if self.is_boundary(v):
                return False

        var d = 0
        for h in self.adjacent_halfedges(f):
            self._set_face(h, b_loop)
            d += 1
        # f's halfedges leave its face (geometry-central forgets this, so
        # its interior halfedge count drifts)
        self._n_interior_halfedges_count -= d
        self._set_next(he_b_prev, he_t_next)
        self._set_next(he_t_prev, he_b_next)
        self._set_halfedge(self.vertex(he_t_next), self.twin(he_b_prev))
        for v in middle:
            self._ensure_vertex_has_boundary_halfedge(v)
        self._set_halfedge(b_loop, he_t_next)
        var cur = he_b_next
        while True:
            var nxt = self.next(cur)
            _ = self._ensure_edge_has_interior_halfedge(self.edge(cur))
            cur = nxt
            if cur == he_t_next:
                break
        self._delete_face(f)
        self._delete_edge_bundle(self.edge(he_b))
        self._modification_tick += 1
        return True

    def remove_vertex(mut self, v: Vertex) raises GeometryError -> Face:
        """Removes an interior vertex and its edges, merging the faces
        around it into one.

        Args:
            v: A vertex not on the boundary.

        Returns:
            The merged face, or the null `Face()` if the faces around `v`
            share an edge or a vertex other than `v` (removing it would
            not leave a simple face).

        Raises:
            GeometryError: If `v` is on the boundary (not implemented, as in
                geometry-central).
        """
        if self.is_boundary(v):
            raise GeometryError(
                .unsupported,
                "remove_vertex: not implemented for a boundary vertex",
            )
        # edges and vertices around v must be distinct
        var unique_edges = Set[Int]()
        var unique_vertices = Set[Int]()
        unique_vertices.add(v.index())

        var to_remove = List[Halfedge]()
        for h in self.outgoing_halfedges(v):
            var ei = self.edge(h).index()
            if ei in unique_edges:
                return Face()
            unique_edges.add(ei)
            to_remove.append(h)

        # the halfedges of the ring around v, which stay
        var ring = List[Halfedge]()
        for out_he in self.outgoing_halfedges(v):  # clockwise
            var ring_he = self.next(out_he)
            var start = len(ring)
            while True:
                var ei = self.edge(ring_he).index()
                if ei in unique_edges:
                    return Face()
                unique_edges.add(ei)
                var vi = self.vertex(ring_he).index()
                if vi in unique_vertices:
                    return Face()
                unique_vertices.add(vi)
                ring.append(ring_he)
                ring_he = self.next(ring_he)
                if self.next(ring_he) == out_he:
                    break
            # that run is counterclockwise: reverse it so the whole ring
            # is clockwise
            var lo = start
            var hi = len(ring) - 1
            while lo < hi:
                ring.swap_elements(lo, hi)
                lo += 1
                hi -= 1

        var keep = self.face(to_remove[0])
        var n = len(ring)
        for i in range(n):
            self._set_next(ring[i], ring[(i + n - 1) % n])  # the list is cw
            self._set_face(ring[i], keep)
        # vertex(h).halfedge must stay valid
        for out_he in to_remove:
            var out_twin = self.twin(out_he)
            var out_vert = self.vertex(out_twin)
            if self.halfedge(out_vert) == out_twin:
                self._set_halfedge(out_vert, self.next(out_he))
        self._set_halfedge(keep, ring[0])

        for h in to_remove:
            # the edge before the face: deleting it reads the face
            var fh = self.face(h)
            self._delete_edge_bundle(self.edge(h))
            if fh != keep:
                self._delete_face(fh)
        self._delete_vertex(v)
        self._modification_tick += 1
        return keep

    def triangulate(mut self, f: Face) raises GeometryError -> List[Face]:
        """Splits a face into triangles, a fan from the tail of
        `halfedge(f)`.

        Args:
            f: A face.

        Returns:
            The triangles, `f` first.

        Raises:
            GeometryError: If `f` is a boundary loop, or the mesh would outgrow
                `MESH_INDEX`.
        """
        if self.is_boundary_loop(f):
            raise GeometryError(
                .unsupported, "triangulate: cannot triangulate boundary loop"
            )
        var out = List[Face]()
        out.append(f)
        if self.is_triangle(f):
            return out^
        var sides = List[Halfedge]()
        for h in self.adjacent_halfedges(f):
            sides.append(h)
        var connect_he = self.halfedge(f)
        for i in range(2, len(sides) - 1):
            connect_he = self.connect_vertices(connect_he, sides[i])
            out.append(self.face(self.twin(connect_he)))
        self._modification_tick += 1
        return out^

    def compress(mut self):
        """Renumbers the elements densely, dropping deleted ones and spare
        capacity, keeping the order of the rest.

        Handles from before are invalid afterward (debug builds check), and
        containers catch up with `sync(mesh)`. Does nothing if the mesh is
        compressed already.
        """
        if self._is_compressed:
            return
        var log = _Renumbering(self._generation + 1)

        # == Halfedges and edges
        var he_new_to_old = List[Int](capacity=self._n_halfedges_count)
        var he_old_to_new = List[Int](
            length=self._n_halfedges_fill_count, fill=INVALID_IND
        )
        var e_new_to_old = List[Int](capacity=self._n_edges_count)
        for i in range(self._n_halfedges_fill_count):
            if Int(self._he_next_arr[i]) != INVALID_IND:
                he_old_to_new[i] = len(he_new_to_old)
                he_new_to_old.append(i)
                if i % 2 == 0:
                    e_new_to_old.append(i // 2)
        self._he_next_arr = _permuted(self._he_next_arr, he_new_to_old)
        self._he_vertex_arr = _permuted(self._he_vertex_arr, he_new_to_old)
        self._he_face_arr = _permuted(self._he_face_arr, he_new_to_old)
        _renumber(self._v_halfedge_arr, he_old_to_new)
        _renumber(self._f_halfedge_arr, he_old_to_new)
        _renumber(self._he_next_arr, he_old_to_new)
        self._n_halfedges_fill_count = self._n_halfedges_count
        self._n_halfedges_capacity_count = self._n_halfedges_count
        self._n_edges_fill_count = self._n_edges_count
        self._n_edges_capacity_count = self._n_edges_count
        log.set(ElementKind.HALFEDGE, he_new_to_old)
        log.set(ElementKind.EDGE, e_new_to_old)

        # == Faces and boundary loops (faces first, then the loops from the
        # back, each in index order)
        var cap = self._n_faces_capacity_count
        var f_new_to_old = List[Int]()
        var f_old_to_new = List[Int](length=cap, fill=INVALID_IND)
        var bl_old = List[Int]()  # by decreasing loop index
        for i in range(cap):
            var is_bl = i >= cap - self._n_boundary_loops_fill_count
            if (i < self._n_faces_fill_count or is_bl) and Int(
                self._f_halfedge_arr[i]
            ) != INVALID_IND:
                f_old_to_new[i] = len(f_new_to_old)
                f_new_to_old.append(i)
                if is_bl:
                    bl_old.append(cap - 1 - i)
        self._f_halfedge_arr = _permuted(self._f_halfedge_arr, f_new_to_old)
        _renumber(self._he_face_arr, f_old_to_new)
        self._n_faces_fill_count = self._n_faces_count
        self._n_faces_capacity_count = (
            self._n_faces_count + self._n_boundary_loops_count
        )
        self._n_boundary_loops_fill_count = self._n_boundary_loops_count
        # loop j is now the j-th surviving loop by old index (the loops are
        # stored from the back, so bl_old runs backward)
        var bl_new_to_old = List[Int](capacity=len(bl_old))
        for j in range(len(bl_old)):
            bl_new_to_old.append(bl_old[len(bl_old) - 1 - j])
        f_new_to_old.resize(self._n_faces_count, 0)
        log.set(ElementKind.FACE, f_new_to_old)
        log.set(ElementKind.BOUNDARY_LOOP, bl_new_to_old)

        # == Vertices
        var v_new_to_old = List[Int](capacity=self._n_vertices_count)
        var v_old_to_new = List[Int](
            length=self._n_vertices_fill_count, fill=INVALID_IND
        )
        for i in range(self._n_vertices_fill_count):
            if Int(self._v_halfedge_arr[i]) != INVALID_IND:
                v_old_to_new[i] = len(v_new_to_old)
                v_new_to_old.append(i)
        self._v_halfedge_arr = _permuted(self._v_halfedge_arr, v_new_to_old)
        _renumber(self._he_vertex_arr, v_old_to_new)
        self._n_vertices_fill_count = self._n_vertices_count
        self._n_vertices_capacity_count = self._n_vertices_count
        log.set(ElementKind.VERTEX, v_new_to_old)

        self._is_compressed = True
        self._generation += 1
        self._tag = MeshTag.make(self._id, self._generation)
        self._modification_tick += 1
        self._renumberings.append(log^)
        self._trim_renumberings()

    # --- Validation ---

    def validate_connectivity(self) raises GeometryError:
        """Checks the halfedge structure for consistency
        (geometry-central's `validate_connectivity`, its implicit-twin
        checks).

        Raises:
            GeometryError: If the connectivity is inconsistent; the message
                describes the first inconsistency found.
        """
        if (
            self.n_interior_halfedges() + self.n_exterior_halfedges()
            != self.n_halfedges()
        ):
            raise GeometryError(
                .connectivity, "n_interior + n_imaginary != n_total halfedges"
            )
        if self._n_halfedges_count > self._n_halfedges_fill_count:
            raise GeometryError(.connectivity, "halfedge count > halfedge fill")
        if self._n_halfedges_fill_count > self._n_halfedges_capacity_count:
            raise GeometryError(
                .connectivity, "halfedge fill > halfedge capacity"
            )
        if self._n_vertices_count > self._n_vertices_fill_count:
            raise GeometryError(.connectivity, "vertex count > vertex fill")
        if self._n_vertices_fill_count > self._n_vertices_capacity_count:
            raise GeometryError(.connectivity, "vertex fill > vertex capacity")
        if self._n_faces_count > self._n_faces_fill_count:
            raise GeometryError(.connectivity, "face count > face fill")
        if (
            self._n_faces_fill_count + self._n_boundary_loops_count
            > self._n_faces_capacity_count
        ):
            raise GeometryError(.connectivity, "face + bl fill > face capacity")

        # == References
        for i in range(self._n_halfedges_fill_count):
            if Int(self._he_next_arr[i]) == INVALID_IND:
                continue
            self._validate_halfedge(i ^ 1, "he.twin()")
            self._validate_halfedge(Int(self._he_next_arr[i]), "he.next()")
            self._validate_vertex(Int(self._he_vertex_arr[i]), "he.vertex()")
            self._validate_edge(i // 2, "he.edge()")
            self._validate_face(Int(self._he_face_arr[i]), "he.face()")
        for i in range(self._n_vertices_fill_count):
            if Int(self._v_halfedge_arr[i]) == INVALID_IND:
                continue
            self._validate_halfedge(
                Int(self._v_halfedge_arr[i]), "v.halfedge()"
            )
        for i in range(self._n_edges_fill_count):
            if Int(self._he_next_arr[2 * i]) == INVALID_IND:
                continue
            self._validate_halfedge(2 * i, "e.halfedge()")
        for i in range(self._n_faces_fill_count):
            if Int(self._f_halfedge_arr[i]) == INVALID_IND:
                continue
            self._validate_halfedge(
                Int(self._f_halfedge_arr[i]), "f.halfedge()"
            )

        # == Edges and twins
        for h in self.halfedges():
            var cur = h
            var count = 0
            while True:
                if self.edge(cur) != self.edge(h):
                    raise GeometryError(
                        .connectivity,
                        (
                            "(he sibling) halfedge sibling doesn't have edge =="
                            " he.edge"
                        ),
                    )
                if count > self.n_halfedges():
                    raise GeometryError(
                        .connectivity,
                        "(he sibling) halfedge sibling doesn't cycle back",
                    )
                cur = self.sibling(cur)
                count += 1
                if cur == h:
                    break
        for e in self.edges():
            for h in self.adjacent_halfedges(e):
                if e != self.edge(h):
                    raise GeometryError(
                        .connectivity,
                        "edge.halfedge doesn't match halfedge.edge",
                    )

        # == Faces and next
        for f in self.faces():
            if self.face(self.halfedge(f)) != f:
                raise GeometryError(
                    .connectivity, "f.halfedge().face() is not f"
                )
            var first = self.halfedge(f)
            var cur = first
            var count = 0
            while True:
                if self.face(cur) != f:
                    raise GeometryError(
                        .connectivity,
                        "face.halfedge doesn't match halfedge.face",
                    )
                cur = self.next(cur)
                count += 1
                if count > self._n_halfedges_count:
                    raise GeometryError(
                        .connectivity, "next forms non-face loop"
                    )
                if cur == first:
                    break
            if count < 2:
                raise GeometryError(.connectivity, "face of degree < 2")

        # == Boundary loops and next
        for b in self.boundary_loops():
            if self.as_boundary_loop(self.as_face(b)) != b:
                raise GeometryError(
                    .connectivity,
                    "b.as_face().as_boundary_loop() is not fixed point",
                )
            if self.face(self.halfedge(b)) != self.as_face(b):
                raise GeometryError(
                    .connectivity, "bl.halfedge().face() is not bl"
                )
            if not self.is_boundary_loop(self.face(self.halfedge(b))):
                raise GeometryError(
                    .connectivity, "bl.halfedge().face() is not a boundary loop"
                )
            var first = self.halfedge(b)
            var cur = first
            var count = 0
            while True:
                if not self.is_boundary_loop(self.face(cur)):
                    raise GeometryError(
                        .connectivity,
                        (
                            "walking around boundary loop yielded he.face()"
                            " which is not a boundary loop"
                        ),
                    )
                if self.as_boundary_loop(self.face(cur)) != b:
                    raise GeometryError(
                        .connectivity,
                        (
                            "(boundary loop) face.halfedge doesn't match"
                            " halfedge.face"
                        ),
                    )
                cur = self.next(cur)
                count += 1
                if count > self._n_halfedges_count:
                    raise GeometryError(
                        .connectivity,
                        "(boundary loop) next forms non-face loop",
                    )
                if cur == first:
                    break
            if count < 2:
                raise GeometryError(
                    .connectivity, "(boundary loop) face of degree < 2"
                )

        # == Halfedge neighborhoods
        var seen = List[Bool](
            length=self._n_halfedges_capacity_count, fill=False
        )
        for h in self.halfedges():
            if not self.is_interior(h):
                if h == self.halfedge(self.edge(h)):
                    raise GeometryError(
                        .connectivity, "exterior halfedge is e.halfedge()"
                    )
                if not self.is_interior(self.twin(h)):
                    raise GeometryError(
                        .connectivity, "he and he.twin() are both exterior"
                    )
            if self.vertex(h) != self.vertex(self.next(self.twin(h))):
                raise GeometryError(
                    .connectivity, "halfedge vertices don't match"
                )
            if seen[h.index()]:
                continue
            var cur = h
            var count = 0
            while True:
                if self.face(cur) != self.face(h):
                    raise GeometryError(
                        .connectivity, "he.next.**.face doesn't match he.face"
                    )
                seen[cur.index()] = True
                cur = self.next(cur)
                count += 1
                if count > self._n_halfedges_count:
                    raise GeometryError(
                        .connectivity, "next forms non-face loop"
                    )
                if cur == h:
                    break

        # == Vertex orbits
        for v in self.vertices():
            var count = 0
            for h in self.outgoing_halfedges(v):
                if count > self._n_halfedges_count:
                    raise GeometryError(
                        .connectivity, "vertex outgoing halfedges has bad cycle"
                    )
                if self.vertex(h) != v:
                    raise GeometryError(
                        .connectivity,
                        "vertex.halfedge doesn't match halfedge.vertex",
                    )
                count += 1

        # == Boundary rules
        for v in self.vertices():
            var boundary_count = 0
            for h in self.outgoing_halfedges(v):
                if not self.is_interior(h):
                    boundary_count += 1
            if boundary_count > 1:
                raise GeometryError(
                    .connectivity, "multiple boundaries incident on vertex"
                )
            if boundary_count > 0:
                if not self.is_interior(self.halfedge(v)):
                    raise GeometryError(
                        .connectivity, "v.halfedge() is exterior"
                    )
                if self.is_interior(self.twin(self.halfedge(v))):
                    raise GeometryError(
                        .connectivity,
                        (
                            "v.halfedge() does not border boundary on a"
                            " boundary vertex"
                        ),
                    )
                if not self.is_boundary(v):
                    raise GeometryError(
                        .connectivity, "computed v.is_boundary is wrong"
                    )

    # ===------------------------------------------------------------------=== #
    # Private methods
    # ===------------------------------------------------------------------=== #

    # --- Tags and checks ---

    def _trim_renumberings(mut self):
        """Drops the oldest renumberings beyond the history kept."""
        var extra = len(self._renumberings) - self._renumbering_history
        if extra > 0:
            var kept = List[_Renumbering]()
            for i in range(extra, len(self._renumberings)):
                kept.append(self._renumberings[i].copy())
            self._renumberings = kept^

    @inline(.always)
    def _index_size[kind: Int](self) -> Int:
        """Returns one past the largest valid index of a kind of handle."""
        comptime match kind:
            case ElementKind.VERTEX:
                return self._n_vertices_fill_count
            case ElementKind.HALFEDGE | ElementKind.CORNER:
                return self._n_halfedges_fill_count
            case ElementKind.EDGE:
                return self._n_edges_fill_count
            case ElementKind.FACE:
                return self._n_faces_capacity_count
            case _:
                return self._n_boundary_loops_fill_count

    @inline(.always)
    def _check[kind: Int](self, e: ElementHandle[kind]) -> Int:
        """Returns the handle's index, asserting (in debug builds) that it
        belongs to this mesh."""
        comptime if MESH_CHECKS:
            debug_assert[assert_mode="safe"](
                e.tag() == 0 or e.tag() == self._tag,
                "expected a handle with this mesh's tag or none, found one",
                " from another mesh or from before compress()",
            )
            debug_assert[assert_mode="safe"](
                0 <= e.index() < self._index_size[kind](),
                "expected an element index below the index size, found one",
                " out of range",
            )
        return e.index()

    @inline(.always)
    def _halfedge_at(self, i: Int) -> Halfedge:
        """Returns the halfedge with index `i`, tagged with this mesh."""
        return Halfedge(index=i, tag=self._tag)

    @inline(.always)
    def _vertex_at(self, i: Int) -> Vertex:
        """Returns the vertex with index `i`, tagged with this mesh."""
        return Vertex(index=i, tag=self._tag)

    @inline(.always)
    def _face_at(self, i: Int) -> Face:
        """Returns the face with index `i`, tagged with this mesh."""
        return Face(index=i, tag=self._tag)

    @inline(.always)
    def _face_is_boundary_loop(self, f: Int) -> Bool:
        """Returns whether face index `f` is a boundary loop's."""
        return f >= self._n_faces_fill_count

    @inline(.always)
    def _element_okay[kind: Int, filter: Int](self, i: Int) -> Bool:
        """Returns whether index `i` is a live element an `ElementRange`
        yields."""
        comptime match kind:
            case ElementKind.VERTEX:
                return Int(self._v_halfedge_arr[i]) != INVALID_IND
            case ElementKind.HALFEDGE:
                if Int(self._he_next_arr[i]) == INVALID_IND:
                    return False
                comptime match filter:
                    case RangeFilter.INTERIOR:
                        return not self._face_is_boundary_loop(
                            Int(self._he_face_arr[i])
                        )
                    case RangeFilter.EXTERIOR:
                        return self._face_is_boundary_loop(
                            Int(self._he_face_arr[i])
                        )
                    case _:
                        return True
            case ElementKind.CORNER:
                return Int(
                    self._he_next_arr[i]
                ) != INVALID_IND and not self._face_is_boundary_loop(
                    Int(self._he_face_arr[i])
                )
            case ElementKind.EDGE:
                return Int(self._he_next_arr[2 * i]) != INVALID_IND
            case ElementKind.FACE:
                return Int(self._f_halfedge_arr[i]) != INVALID_IND
            case _:
                return (
                    Int(
                        self._f_halfedge_arr[
                            self._n_faces_capacity_count - 1 - i
                        ]
                    )
                    != INVALID_IND
                )

    # --- Mutation ---

    def _collapse_pinches(self, he_a0: Halfedge) -> Bool:
        """Returns whether collapsing `he_a0`'s edge would pinch the mesh: a
        path of two edges from its tip back to its tail, other than around a
        face beside it."""
        var v_a = self.vertex(he_a0)
        for he1 in self.outgoing_halfedges(self.tip_vertex(he_a0)):
            for he2 in self.outgoing_halfedges(self.tip_vertex(he1)):
                var around_a = self.next(he_a0) == he1 and self.next(he1) == he2
                var around_b = (
                    self.twin(self.next(self.twin(he1))) == he_a0
                    and self.twin(self.next(self.twin(he2))) == he1
                )
                if not around_a and not around_b:
                    if self.tip_vertex(he2) == v_a:
                        return True
        return False

    # --- Mutation helpers: element creation and deletion ---

    @inline(.always)
    def _set_next(mut self, h: Halfedge, n: Halfedge):
        """Sets the next halfedge of `h` to `n`."""
        self._he_next_arr[h.index()] = _Index(n.index())

    @inline(.always)
    def _set_vertex(mut self, h: Halfedge, v: Vertex):
        """Sets the tail vertex of `h` to `v`."""
        self._he_vertex_arr[h.index()] = _Index(v.index())

    @inline(.always)
    def _set_face(mut self, h: Halfedge, f: Face):
        """Sets the face of `h` to `f`."""
        self._he_face_arr[h.index()] = _Index(f.index())

    @inline(.always)
    def _set_halfedge(mut self, v: Vertex, h: Halfedge):
        """Sets the outgoing halfedge of `v` to `h`."""
        self._v_halfedge_arr[v.index()] = _Index(h.index())

    @inline(.always)
    def _set_halfedge(mut self, f: Face, h: Halfedge):
        """Sets the halfedge of `f` to `h`."""
        self._f_halfedge_arr[f.index()] = _Index(h.index())

    @staticmethod
    def _grown(capacity: Int, need: Int) raises GeometryError -> Int:
        """Returns the doubled capacity (geometry-central's growth), at most
        what `MESH_INDEX` can index; raises if that is less than `need`."""
        var n = min(max(2 * capacity, need), _MAX_INDEX + 1)
        if n < need:
            raise GeometryError(
                .value, "ManifoldSurfaceMesh: too large for MESH_INDEX"
            )
        return n

    def _new_vertex(mut self) raises GeometryError -> Vertex:
        """Adds a new vertex and returns it."""
        if self._n_vertices_fill_count >= self._n_vertices_capacity_count:
            var n = Self._grown(
                self._n_vertices_capacity_count,
                self._n_vertices_fill_count + 1,
            )
            _grow(self._v_halfedge_arr, n)
            self._n_vertices_capacity_count = n
        self._n_vertices_fill_count += 1
        self._n_vertices_count += 1
        self._modification_tick += 1
        self._is_compressed = False
        return self._vertex_at(self._n_vertices_fill_count - 1)

    def _new_edge_triple(
        mut self, on_boundary: Bool
    ) raises GeometryError -> Halfedge:
        """Adds a new edge and its two halfedges, and returns the edge's
        halfedge; `on_boundary` if one of them will be exterior."""
        if self._n_halfedges_fill_count + 1 >= self._n_halfedges_capacity_count:
            var n = Self._grown(
                self._n_halfedges_capacity_count,
                self._n_halfedges_fill_count + 2,
            )
            _grow(self._he_next_arr, n)
            _grow(self._he_vertex_arr, n)
            _grow(self._he_face_arr, n)
            self._n_halfedges_capacity_count = n
            self._n_edges_capacity_count = n // 2
        self._n_halfedges_fill_count += 2
        self._n_halfedges_count += 2
        self._n_interior_halfedges_count += 1 if on_boundary else 2
        self._n_edges_fill_count += 1
        self._n_edges_count += 1
        self._modification_tick += 1
        self._is_compressed = False
        return self._halfedge_at(self._n_halfedges_fill_count - 2)

    def _new_face(mut self) raises GeometryError -> Face:
        """Adds a new face and returns it."""
        if (
            self._n_faces_fill_count + self._n_boundary_loops_fill_count
            >= self._n_faces_capacity_count
        ):
            self._expand_face_storage()
        self._n_faces_count += 1
        self._n_faces_fill_count += 1
        self._modification_tick += 1
        self._is_compressed = False
        return self._face_at(self._n_faces_fill_count - 1)

    def _new_boundary_loop(mut self) raises GeometryError -> Face:
        """Adds a new boundary loop, and returns it as its face."""
        if (
            self._n_faces_fill_count + self._n_boundary_loops_fill_count
            >= self._n_faces_capacity_count
        ):
            self._expand_face_storage()
        self._n_boundary_loops_count += 1
        self._n_boundary_loops_fill_count += 1
        self._modification_tick += 1
        self._is_compressed = False
        return self._face_at(
            self._n_faces_capacity_count - self._n_boundary_loops_fill_count
        )

    def _expand_face_storage(mut self) raises GeometryError:
        """Doubles the face array, moving the boundary loops (stored from
        the back) to its new end."""
        var old = self._n_faces_capacity_count
        var n = Self._grown(
            old,
            self._n_faces_fill_count + self._n_boundary_loops_fill_count + 1,
        )
        _grow(self._f_halfedge_arr, n)
        for i_back in range(self._n_boundary_loops_fill_count):
            var i_old = old - i_back - 1
            var i_new = n - i_back - 1
            self._f_halfedge_arr[i_new] = self._f_halfedge_arr[i_old]
            self._f_halfedge_arr[i_old] = _Index(INVALID_IND)
        for i in range(self._n_halfedges_fill_count):
            if Int(self._he_next_arr[i]) == INVALID_IND:
                continue
            if Int(self._he_face_arr[i]) >= self._n_faces_fill_count:
                self._he_face_arr[i] += _Index(n - old)
        self._n_faces_capacity_count = n
        self._modification_tick += 1

    def _delete_edge_bundle(mut self, e: Edge):
        """Deletes an edge and its two halfedges (reading their faces, so
        before those are deleted)."""
        for i in range(2 * e.index(), 2 * e.index() + 2):
            self._n_halfedges_count -= 1
            if not self._face_is_boundary_loop(Int(self._he_face_arr[i])):
                self._n_interior_halfedges_count -= 1
            self._he_next_arr[i] = _Index(INVALID_IND)
            self._he_vertex_arr[i] = _Index(INVALID_IND)
            self._he_face_arr[i] = _Index(INVALID_IND)
        self._n_edges_count -= 1
        self._modification_tick += 1
        self._is_compressed = False

    def _delete_vertex(mut self, v: Vertex):
        """Marks a vertex dead."""
        self._v_halfedge_arr[v.index()] = _Index(INVALID_IND)
        self._n_vertices_count -= 1
        self._modification_tick += 1
        self._is_compressed = False

    def _delete_face(mut self, f: Face):
        """Marks a face dead."""
        self._f_halfedge_arr[f.index()] = _Index(INVALID_IND)
        self._n_faces_count -= 1
        self._modification_tick += 1
        self._is_compressed = False

    def _ensure_edge_has_interior_halfedge(mut self, e: Edge) -> Bool:
        """Makes `halfedge(e)` interior (by `switch_halfedge_sides`);
        returns whether it had to."""
        if not self.is_interior(self.halfedge(e)):
            _ = self.switch_halfedge_sides(e)
            self._modification_tick += 1
            return True
        return False

    def _ensure_vertex_has_boundary_halfedge(mut self, v: Vertex):
        """Turns `halfedge(v)` until its twin is exterior (the boundary
        convention)."""
        while True:
            var he_t = self.twin(self.halfedge(v))
            if not self.is_interior(he_t):
                break
            self._set_halfedge(v, self.next(he_t))
        self._modification_tick += 1

    # --- Validation ---

    def _validate_vertex(self, i: Int, msg: StaticString) raises GeometryError:
        """Raises `msg` if `i` is not a live vertex index."""
        if (
            i < 0
            or i >= self._n_vertices_fill_count
            or Int(self._v_halfedge_arr[i]) == INVALID_IND
        ):
            raise GeometryError(.connectivity, t"{msg} - bad vertex reference")

    def _validate_halfedge(
        self, i: Int, msg: StaticString
    ) raises GeometryError:
        """Raises `msg` if `i` is not a live halfedge index."""
        if (
            i < 0
            or i >= self._n_halfedges_fill_count
            or Int(self._he_next_arr[i]) == INVALID_IND
        ):
            raise GeometryError(
                .connectivity, t"{msg} - bad halfedge reference"
            )

    def _validate_edge(self, i: Int, msg: StaticString) raises GeometryError:
        """Raises `msg` if `i` is not a live edge index."""
        if (
            i < 0
            or i >= self._n_edges_fill_count
            or Int(self._he_next_arr[2 * i]) == INVALID_IND
        ):
            raise GeometryError(.connectivity, t"{msg} - bad edge reference")

    def _validate_face(self, i: Int, msg: StaticString) raises GeometryError:
        """Raises `msg` if `i` is not a live face or boundary loop index."""
        if (
            i < 0
            or i >= self._n_faces_capacity_count
            or Int(self._f_halfedge_arr[i]) == INVALID_IND
            or (
                i >= self._n_faces_fill_count
                and i
                < self._n_faces_capacity_count
                - self._n_boundary_loops_fill_count
            )
        ):
            raise GeometryError(.connectivity, t"{msg} - bad face reference")
