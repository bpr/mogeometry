# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/utilities/knn.h and
# src/utilities/knn.cpp (commit 019669d, MIT License, Copyright (c)
# 2017-2019 Nicholas Sharp and the geometry-central contributors); see
# NOTICE. geometry-central wraps nanoflann; the tree here is written anew,
# shaped like nanoflann's (leaves of 10, median splits).
# ===----------------------------------------------------------------------=== #
"""Finds the nearest neighbors of points in 3D, with a k-d tree.

`NearestNeighborFinder` builds a k-d tree over a list of points once and
answers four queries: the `k` points nearest a position
(`k_nearest`), the `k` nearest other points of one of its points
(`k_nearest_neighbors`) or of all of them (`all_k_nearest_neighbors`),
and the points within a distance (`radius_search`). Results are sorted
by distance, nearest first; ties are broken by the smaller index, so
every query is deterministic.

The tree is nanoflann's kind: leaves of up to 10 points, each node split
at the median of its widest coordinate, with the points copied in the
tree's order so that a leaf's are contiguous. A query visits the near
child first and the far one only if the far child's box is no farther
than the current `k`-th distance (nanoflann's bound). Large trees are
built in parallel (the top levels a level at a time, then the subtrees
below them at once) into the tree the serial recursion builds, and
`all_k_nearest_neighbors` runs its queries in parallel.

*Differences from geometry-central:* geometry-central wraps nanoflann,
whose order among points at exactly the same distance depends on how
its tree was traversed; here they are ordered by index. `k_nearest`
raises (as geometry-central does) when `k` exceeds the number of points.

Examples:

```mojo
var finder = NearestNeighborFinder(points)
var near = finder.k_nearest(Vector3(0.5, 0.5, 0.5), 4)
var neigh = finder.k_nearest_neighbors(0, 10)  # not 0 itself
var all_neigh = finder.all_k_nearest_neighbors(10)  # point i's at 10 i
var ball = finder.radius_search(Vector3.zero(), 0.25)
```
"""

from std.math import inf

from molina.parallel import chunk_scratch, max_threads, parallel_ranges

from mogeometry.errors import GeometryError
from mogeometry.utilities.parallel_utilities import imm_ptr, mut_ptr
from mogeometry.utilities.vector3 import Vector3

comptime _LEAF_SIZE = 10
comptime _PARALLEL_QUERIES = 256
"""`all_k_nearest_neighbors` on fewer points runs serially (a query takes
a few microseconds)."""
comptime _PARALLEL_BUILD = 16_384
"""Trees over fewer points are built serially."""
comptime _SUBTREES_PER_THREAD = 4
"""The parallel build splits the top levels until there are this many
subtrees per thread (so that uneven ones even out)."""
comptime _SHRINK = 1.0 - 1e-9
"""Scales a node's distance bound down before it is compared, so that
roundoff (or fused multiply-adds) in the bound can never prune a node
holding a point at the current `k`-th distance."""


@fieldwise_init
struct _Node(TrivialRegisterPassable):
    """A node of the tree. Its left child, if it has one, is the next node
    (the tree is stored depth first)."""

    var split: Float64
    """The splitting value: the left child holds the points at or below
    it, the right those at or above."""
    var begin: Int32
    """The node's first position in the tree order."""
    var end: Int32
    """One past the node's last position in the tree order."""
    var dim: Int32
    """The splitting coordinate, or -1 for a leaf."""
    var right: Int32
    """The right child, for an inner node."""


struct NearestNeighborFinder(Movable):
    """Answers nearest-neighbor queries on a fixed set of points with a k-d
    tree.

    This is geometry-central's `NearestNeighborFinder`.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _points: List[Vector3]
    """The points, as given."""
    var _order: List[Int]
    """The point indices in tree order: each node's points are a
    contiguous run."""
    var _tree_points: List[Vector3]
    """The points in tree order (`_points[_order[t]]`), so that a leaf's
    are contiguous in memory."""
    var _nodes: List[_Node]
    """The nodes, depth first; the root is node 0."""
    var _depth: Int
    """The number of nodes on the longest path from the root to a leaf."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, points: List[Vector3]):
        """Builds the tree.

        Args:
            points: The points; queries return indices into this list.
        """
        self._points = points.copy()
        var n = len(points)
        self._order = List[Int](capacity=n)
        for i in range(n):
            self._order.append(i)
        self._tree_points = points.copy()
        self._nodes = List[_Node]()
        self._depth = 0
        if n >= _PARALLEL_BUILD:
            self._build_parallel()
        elif n > 0:
            self._depth = _build_subtree(
                mut_ptr(self._tree_points),
                mut_ptr(self._order),
                0,
                n,
                1,
                self._nodes,
            )

    def _build_parallel(mut self):
        """Builds the tree as `_build_subtree` does, in parallel: the top
        levels breadth first (each level's ranges split at once), then the
        subtrees below them each on its own, then all of it laid out depth
        first. Every range is split as the serial build splits it, so the
        tree is the same."""
        var pts = mut_ptr(self._tree_points)
        var order = mut_ptr(self._order)
        var top = List[_TopNode]()
        top.append(_TopNode(0, len(self._points), 1))
        var level: List[Int] = [0]
        var enough = _SUBTREES_PER_THREAD * max_threads()
        while len(level) > 0 and len(level) < enough:
            # SAFETY: `split_level` writes every entry before one is read.
            var splits = List[_Split](unsafe_uninit_length=len(level))
            var sp = mut_ptr(splits)
            var lp = imm_ptr(level)
            var tp = imm_ptr(top)

            def split_level(
                chunk: Int, lo: Int, hi: Int
            ) {pts, order, sp, lp, tp}:
                # SAFETY: `i` is below `len(level)`, the length of `level` and
                # `splits`, and `level` holds indices of `top`; the four lists
                # outlive the loop and are not resized in it. The nodes of one
                # level cover disjoint ranges of the tree order, so no two
                # threads share a point or a split.
                for i in range(lo, hi):
                    ref t = tp.unsafe_offset(lp.unsafe_offset(i)[])[]
                    sp.unsafe_offset(i)[] = _split(pts, order, t.begin, t.end)

            parallel_ranges(len(level), 2, split_level)
            var next = List[Int]()
            for i in range(len(level)):
                var s = splits[i]
                if s.dim < 0:
                    continue  # a leaf
                var idx = level[i]
                var begin = top[idx].begin
                var end = top[idx].end
                var depth = top[idx].depth
                top[idx].dim = s.dim
                top[idx].split = s.split
                top[idx].left = len(top)
                top.append(_TopNode(begin, s.mid, depth + 1))
                top[idx].right = len(top)
                top.append(_TopNode(s.mid, end, depth + 1))
                next.append(top[idx].left)
                next.append(top[idx].right)
            level = next^
        for t in top:
            self._depth = max(self._depth, t.depth)

        # the subtrees below, each into its own list
        var n_sub = len(level)
        var subtrees = List[List[_Node]](length=n_sub, fill=List[_Node]())
        var depths = List[Int](length=n_sub, fill=0)
        var stp = mut_ptr(subtrees)
        var dp = mut_ptr(depths)
        var li = imm_ptr(level)
        var ti = imm_ptr(top)

        def build_subtrees(
            chunk: Int, lo: Int, hi: Int
        ) {pts, order, stp, dp, li, ti}:
            # SAFETY: `i` is below `n_sub`, the length of `level`, `subtrees`,
            # and `depths`, and `level` holds indices of `top`; the lists
            # outlive the loop and are not resized in it. The subtrees cover
            # disjoint ranges of the tree order, so no two threads share a
            # point, a subtree, or a depth.
            for i in range(lo, hi):
                ref t = ti.unsafe_offset(li.unsafe_offset(i)[])[]
                var nodes = List[_Node]()
                dp.unsafe_offset(i)[] = _build_subtree(
                    pts, order, t.begin, t.end, t.depth, nodes
                )
                stp.unsafe_offset(i)[] = nodes^

        parallel_ranges(n_sub, 2, build_subtrees)
        for i in range(n_sub):
            top[level[i]].subtree = i
            self._depth = max(self._depth, depths[i])
        _ = level^  # read through untracked pointers
        self._lay_out(top, 0, subtrees)

    def _lay_out(
        mut self, top: List[_TopNode], idx: Int, subtrees: List[List[_Node]]
    ):
        """Appends the nodes of top node `idx`'s subtree, depth first."""
        ref t = top[idx]
        if t.subtree >= 0:
            var offset = len(self._nodes)
            for nd in subtrees[t.subtree]:
                var copy = nd
                if copy.right >= 0:
                    copy.right += Int32(offset)
                self._nodes.append(copy)
            return
        var node = len(self._nodes)
        self._nodes.append(
            _Node(t.split, Int32(t.begin), Int32(t.end), Int32(t.dim), -1)
        )
        if t.dim < 0:
            return
        self._lay_out(top, t.left, subtrees)
        self._nodes[node].right = Int32(len(self._nodes))
        self._lay_out(top, t.right, subtrees)

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def n_points(self) -> Int:
        """Returns the number of points in the tree.

        Returns:
            The count.
        """
        return len(self._points)

    def _search(
        self,
        query: Vector3,
        k: Int,
        mut d2s: List[Float64],
        mut found: List[Int],
        mut stack: List[Int],
        mut gaps: List[Vector3],
    ) -> Int:
        """Finds the `k` points nearest `query`, by (squared distance,
        index), into `found[:count]` (their squared distances in
        `d2s[:count]`), and returns `count`, which is `k` unless there are
        fewer points. `d2s` and `found` need `k` entries, `stack` and `gaps`
        `_depth + 1`.

        A node is skipped when its box (the region its ancestors' splits
        leave it, as far as the query is concerned: per coordinate, the
        distance to the nearest splitting plane between them) is farther
        than the current `k`-th point, as nanoflann does."""
        if len(self._points) == 0 or k <= 0:
            return 0
        # SAFETY: there is a point, so node 0 exists; a node's children are
        # nodes, and its range is one of the tree order, where `_tree_points`
        # and `_order` have an entry per point. An inner node is popped before
        # its two children are pushed, so the stack holds at most one entry per
        # level of the tree, and the caller gives `stack` and `gaps` more than
        # `_depth` entries. `j` and `count` stay at most `k`, and below it when
        # written at, in the caller's `k` entries of `d2s` and `found`.
        var nodes = self._nodes.unsafe_ptr()
        var pts = self._tree_points.unsafe_ptr()
        var order = self._order.unsafe_ptr()
        var dp = d2s.unsafe_ptr()
        var ip = found.unsafe_ptr()
        var sp = stack.unsafe_ptr()
        var gp = gaps.unsafe_ptr()
        var count = 0
        var worst = inf[.float64]()
        sp.unsafe_offset(0)[] = 0
        gp.unsafe_offset(0)[] = Vector3.zero()
        var top = 1
        while top > 0:
            top -= 1
            var node = sp.unsafe_offset(top)[]
            var gap = gp.unsafe_offset(top)[]
            if count == k and gap.norm2() * _SHRINK > worst:
                continue
            var nd = nodes.unsafe_offset(node)[]
            if nd.dim < 0:
                for t in range(Int(nd.begin), Int(nd.end)):
                    var d2 = (query - pts.unsafe_offset(t)[]).norm2()
                    if d2 > worst:
                        continue
                    var i = order.unsafe_offset(t)[]
                    if count == k:
                        if d2 == worst and i > ip.unsafe_offset(k - 1)[]:
                            continue
                        count -= 1  # the worst drops out
                    # insertion: the lists are short (k)
                    var j = count
                    while j > 0 and (
                        dp.unsafe_offset(j - 1)[] > d2
                        or (
                            dp.unsafe_offset(j - 1)[] == d2
                            and ip.unsafe_offset(j - 1)[] > i
                        )
                    ):
                        dp.unsafe_offset(j)[] = dp.unsafe_offset(j - 1)[]
                        ip.unsafe_offset(j)[] = ip.unsafe_offset(j - 1)[]
                        j -= 1
                    dp.unsafe_offset(j)[] = d2
                    ip.unsafe_offset(j)[] = i
                    count += 1
                    if count == k:
                        worst = dp.unsafe_offset(k - 1)[]
                continue
            var dim = Int(nd.dim)
            var diff = query[dim] - nd.split
            var near = node + 1
            var far = Int(nd.right)
            if diff > 0.0:
                near = far
                far = node + 1
            # the far child first on the stack, so the near one is next
            var far_gap = gap
            far_gap[dim] = diff
            sp.unsafe_offset(top)[] = far
            gp.unsafe_offset(top)[] = far_gap
            sp.unsafe_offset(top + 1)[] = near
            gp.unsafe_offset(top + 1)[] = gap
            top += 2
        return count

    def _scratch(self, k: Int) -> _Scratch:
        return _Scratch(k, self._depth + 1)

    def k_nearest(
        self, query: Vector3, k: Int
    ) raises GeometryError -> List[Int]:
        """Returns the `k` points nearest a position, nearest first.

        Args:
            query: The position.
            k: How many points.

        Returns:
            Their indices.

        Raises:
            GeometryError: If `k` exceeds the number of points or is negative.
        """
        if k < 0:
            raise GeometryError(.value, "k_nearest: k is negative")
        if k > len(self._points):
            raise GeometryError(.value, "k is greater than number of points")
        var s = self._scratch(k)
        var count = self._search(query, k, s.d2s, s.found, s.stack, s.gaps)
        var out = List[Int](capacity=count)
        for i in range(count):
            out.append(s.found[i])
        return out^

    def k_nearest_neighbors(
        self, source: Int, k: Int
    ) raises GeometryError -> List[Int]:
        """Returns the `k` points nearest one of the points, nearest first,
        leaving it out.

        As geometry-central does, this finds the `k + 1` nearest to the
        point's position and drops the point itself, or, if it is not among
        them (other points coincide with it), the farthest.

        Args:
            source: The index of the point.
            k: How many neighbors.

        Returns:
            Their indices.

        Raises:
            GeometryError: If `k + 1` exceeds the number of points, `k` is
                negative, or `source` is out of range.
        """
        if source < 0 or source >= len(self._points):
            raise GeometryError(
                .index, t"k_nearest_neighbors: no point with index {source}"
            )
        if k < 0:
            raise GeometryError(.value, "k_nearest_neighbors: k is negative")
        if k >= len(self._points):
            raise GeometryError(.value, "k+1 is greater than number of points")
        var out = self.k_nearest(self._points[source], k + 1)
        for i in range(len(out)):
            if out[i] == source:
                _ = out.pop(i)
                return out^
        _ = out.pop()
        return out^

    def all_k_nearest_neighbors(self, k: Int) raises GeometryError -> List[Int]:
        """Returns the `k` nearest other points of every point, as
        `k_nearest_neighbors` finds them, in one list.

        The queries run in the tree's order, so that consecutive ones
        visit the same nodes: on a large cloud this is several times
        faster than calling `k_nearest_neighbors` point by point; blocks
        of that order run in parallel (each query writes its own point's
        neighbors, so the result is the serial one). (Not in
        geometry-central.)

        Args:
            k: How many neighbors per point.

        Returns:
            Point `i`'s neighbors, nearest first, at `[i * k, (i + 1) * k)`.

        Raises:
            GeometryError: If `k + 1` exceeds the number of points (there are
                some), or `k` is negative.
        """
        var n = len(self._points)
        if k < 0:
            raise GeometryError(
                .value, "all_k_nearest_neighbors: k is negative"
            )
        if n == 0:
            return List[Int]()
        if k >= n:
            raise GeometryError(.value, "k+1 is greater than number of points")
        # SAFETY: each query writes all `k` entries of its point: it finds
        # `k + 1` distinct points (there are as many), at most one of them the
        # point itself.
        var out = List[Int](unsafe_uninit_length=n * k)
        # SAFETY: `out` outlives the loop, which does not resize it.
        var op = out.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        var order = self._order.unsafe_ptr()
        var pts = self._tree_points.unsafe_ptr()

        # each query writes only its own point's k entries, so chunks of the
        # tree order run in parallel with the serial result
        def queries(chunk: Int, lo: Int, hi: Int) {self, op, order, pts, k}:
            var s = self._scratch(k + 1)
            # SAFETY: `t` is below `n`, the length of `_order` and
            # `_tree_points`. `_order` is a permutation of the points, so
            # `source` is below `n` and each query writes its own `k` of the
            # `n * k` entries of `out`. `found` has `k + 1` entries.
            for t in range(lo, hi):
                var source = order.unsafe_offset(t)[]
                _ = self._search(
                    pts.unsafe_offset(t)[],
                    k + 1,
                    s.d2s,
                    s.found,
                    s.stack,
                    s.gaps,
                )
                # drop the point itself, or the farthest if it is not found
                var fp = s.found.unsafe_ptr()
                var at = source * k
                var j = 0
                for i in range(k + 1):
                    var q = fp.unsafe_offset(i)[]
                    if q == source:
                        continue
                    if j == k:
                        break
                    op.unsafe_offset(at + j)[] = q
                    j += 1

        parallel_ranges(n, _PARALLEL_QUERIES, queries)
        return out^

    def radius_search(self, query: Vector3, radius: Float64) -> List[Int]:
        """Returns the points strictly within a distance of a position,
        nearest first.

        Args:
            query: The position.
            radius: The distance (not squared).

        Returns:
            Their indices.
        """
        var r2 = radius * radius
        var d2s = List[Float64]()
        var found = List[Int]()
        if len(self._points) == 0:
            return found^
        var stack = List[Int]()
        stack.append(0)
        while len(stack) > 0:
            var node = stack.pop()
            var nd = self._nodes[node]
            if nd.dim < 0:
                for t in range(Int(nd.begin), Int(nd.end)):
                    var d2 = (query - self._tree_points[t]).norm2()
                    if d2 < r2:
                        d2s.append(d2)
                        found.append(self._order[t])
                continue
            var diff = query[Int(nd.dim)] - nd.split
            if diff <= 0.0 or diff * diff < r2:
                stack.append(node + 1)
            if diff >= 0.0 or diff * diff < r2:
                stack.append(Int(nd.right))
        # sort by (distance, index)
        var perm = List[Int](capacity=len(found))
        for i in range(len(found)):
            perm.append(i)
        _sort_by_key(perm, d2s, found)
        var out = List[Int](capacity=len(found))
        for i in perm:
            out.append(found[i])
        return out^


struct _Scratch(Movable):
    """The buffers of one query at a time."""

    var d2s: List[Float64]
    var found: List[Int]
    var stack: List[Int]
    var gaps: List[Vector3]

    def __init__(out self, k: Int, depth: Int):
        # padded, so that parallel queries' buffers share no cache line
        self.d2s = chunk_scratch(max(k, 1), Float64(0.0))
        self.found = chunk_scratch(max(k, 1), 0)
        self.stack = chunk_scratch(depth + 1, 0)
        self.gaps = chunk_scratch(depth + 1, Vector3.zero())


comptime _PointsPtr = Pointer[Vector3, MutUnsafeUntrackedOrigin]
comptime _OrderPtr = Pointer[Int, MutUnsafeUntrackedOrigin]


@inline(.always)
def _less(
    points: _PointsPtr, order: _OrderPtr, a: Int, b: Int, dim: Int
) -> Bool:
    """Whether the point at tree position `a` comes before the one at `b`
    along coordinate `dim` (then by index)."""
    # SAFETY: the caller passes positions in the tree order, below the length of
    # both lists, in a range that no other thread works on.
    var ka = points.unsafe_offset(a)[][dim]
    var kb = points.unsafe_offset(b)[][dim]
    return ka < kb or (
        ka == kb and order.unsafe_offset(a)[] < order.unsafe_offset(b)[]
    )


@inline(.always)
def _swap(points: _PointsPtr, order: _OrderPtr, a: Int, b: Int):
    """Swaps tree positions `a` and `b`."""
    # SAFETY: the caller passes positions in the tree order, below the length of
    # both lists, in a range that no other thread works on.
    var t = order.unsafe_offset(a)[]
    order.unsafe_offset(a)[] = order.unsafe_offset(b)[]
    order.unsafe_offset(b)[] = t
    var u = points.unsafe_offset(a)[]
    points.unsafe_offset(a)[] = points.unsafe_offset(b)[]
    points.unsafe_offset(b)[] = u


@fieldwise_init
struct _Split(TrivialRegisterPassable):
    """How a range of the tree order is split: along `dim` (-1 for a
    leaf), at position `mid`, by the value `split`."""

    var dim: Int
    var mid: Int
    var split: Float64


struct _TopNode(Copyable):
    """A node of the tree's top levels while it is built in parallel."""

    var begin: Int
    var end: Int
    var depth: Int
    var dim: Int
    """The splitting coordinate, or -1 for a leaf."""
    var split: Float64
    var left: Int
    """The left child's index among the top nodes."""
    var right: Int
    var subtree: Int
    """For a node below the top levels, its subtree's index, else -1."""

    def __init__(out self, begin: Int, end: Int, depth: Int):
        self.begin = begin
        self.end = end
        self.depth = depth
        self.dim = -1
        self.split = 0.0
        self.left = -1
        self.right = -1
        self.subtree = -1


def _split(
    points: _PointsPtr, order: _OrderPtr, begin: Int, end: Int
) -> _Split:
    """Splits the tree order's range `begin:end` at the median of its
    widest coordinate (reordering it), or returns a leaf: at most
    `_LEAF_SIZE` points, or all of them at one position."""
    if end - begin <= _LEAF_SIZE:
        return _Split(-1, 0, 0.0)
    # the widest coordinate
    # SAFETY: the caller passes a range of the tree order that no other thread
    # works on, and it is not empty here, so `begin`, `k`, and `mid` are
    # positions in it.
    var lo = points.unsafe_offset(begin)[]
    var hi = lo
    for k in range(begin + 1, end):
        var p = points.unsafe_offset(k)[]
        lo = lo.componentwise_min(p)
        hi = hi.componentwise_max(p)
    var extent = hi - lo
    var dim = 0
    if extent.y > extent[dim]:
        dim = 1
    if extent.z > extent[dim]:
        dim = 2
    if not (extent[dim] > 0.0):
        return _Split(-1, 0, 0.0)  # all points coincide: one leaf
    # the median along it, by quickselect; the left child gets the points
    # before it (all <= split), the right the rest (all >= split)
    var mid = (begin + end) // 2
    _select(points, order, begin, end, mid, dim)
    # SAFETY: `mid` is in the range, as above.
    return _Split(dim, mid, points.unsafe_offset(mid)[][dim])


def _select(
    points: _PointsPtr,
    order: _OrderPtr,
    begin: Int,
    end: Int,
    nth: Int,
    dim: Int,
):
    """Reorders the tree order's range `begin:end` so that position `nth`
    holds the point that sorting by coordinate `dim` (then index) would put
    there, with no greater point before it and no smaller after."""
    var lo = begin
    var hi = end - 1
    while lo < hi:
        # median of three as the pivot
        var m = (lo + hi) // 2
        if _less(points, order, m, lo, dim):
            _swap(points, order, m, lo)
        if _less(points, order, hi, lo, dim):
            _swap(points, order, hi, lo)
        if _less(points, order, hi, m, dim):
            _swap(points, order, hi, m)
        _swap(points, order, m, hi)  # the pivot to the end
        var store = lo
        for k in range(lo, hi):
            if _less(points, order, k, hi, dim):
                _swap(points, order, k, store)
                store += 1
        _swap(points, order, store, hi)
        if store == nth:
            return
        elif store < nth:
            lo = store + 1
        else:
            hi = store - 1


def _build_subtree(
    points: _PointsPtr,
    order: _OrderPtr,
    begin: Int,
    end: Int,
    depth: Int,
    mut nodes: List[_Node],
) -> Int:
    """Appends the subtree over the tree order's range `begin:end`, depth
    first (a node's left child is the next node), at depth `depth`, and
    returns the depth of its deepest node."""
    var node = len(nodes)
    nodes.append(_Node(0.0, Int32(begin), Int32(end), -1, -1))
    var s = _split(points, order, begin, end)
    if s.dim < 0:
        return depth
    nodes[node].dim = Int32(s.dim)
    nodes[node].split = s.split
    var deepest = _build_subtree(points, order, begin, s.mid, depth + 1, nodes)
    nodes[node].right = Int32(len(nodes))
    return max(
        deepest, _build_subtree(points, order, s.mid, end, depth + 1, nodes)
    )


def _sort_by_key(mut perm: List[Int], key: List[Float64], tie: List[Int]):
    """Sorts `perm` by `(key[p], tie[p])`, by merge sort."""
    var n = len(perm)
    var tmp = List[Int](length=n, fill=0)
    var width = 1
    while width < n:
        var lo = 0
        while lo < n:
            var mid = min(lo + width, n)
            var hi = min(lo + 2 * width, n)
            var a = lo
            var b = mid
            var k = lo
            while a < mid and b < hi:
                var pa = perm[a]
                var pb = perm[b]
                if key[pb] < key[pa] or (
                    key[pb] == key[pa] and tie[pb] < tie[pa]
                ):
                    tmp[k] = pb
                    b += 1
                else:
                    tmp[k] = pa
                    a += 1
                k += 1
            while a < mid:
                tmp[k] = perm[a]
                a += 1
                k += 1
            while b < hi:
                tmp[k] = perm[b]
                b += 1
                k += 1
            lo = hi
        for i in range(n):
            perm[i] = tmp[i]
        width *= 2
