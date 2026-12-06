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
answers three queries: the `k` points nearest a position
(`k_nearest`), the `k` nearest other points of one of its points
(`k_nearest_neighbors`), and the points within a distance
(`radius_search`). Results are sorted by distance, nearest first; ties
are broken by the smaller index, so every query is deterministic.

The tree is nanoflann's kind: leaves of up to 10 points, each node split
at the median of its widest coordinate. A query visits the near child
first and the far one only if the splitting plane is no farther than
the current `k`-th distance.

*Differences from geometry-central:* geometry-central wraps nanoflann,
whose order among points at exactly the same distance depends on how
its tree was traversed; here they are ordered by index. `k_nearest`
raises (as geometry-central does) when `k` exceeds the number of points.

Examples:

```mojo
var finder = NearestNeighborFinder(points)
var near = finder.k_nearest(Vector3(0.5, 0.5, 0.5), 4)
var neigh = finder.k_nearest_neighbors(0, 10)  # not 0 itself
var ball = finder.radius_search(Vector3.zero(), 0.25)
```
"""

from mogeometry.utilities.vector3 import Vector3

comptime _LEAF_SIZE = 10


struct _Candidates(Movable):
    """The `k` best points found so far, sorted by (squared distance,
    index)."""

    var d2: List[Float64]
    var index: List[Int]
    var k: Int

    def __init__(out self, k: Int):
        self.d2 = List[Float64](capacity=k + 1)
        self.index = List[Int](capacity=k + 1)
        self.k = k

    def take(deinit self) -> List[Int]:
        return self.index^

    def full(self) -> Bool:
        return len(self.index) >= self.k

    def worst(self) -> Float64:
        return self.d2[len(self.d2) - 1]

    def offer(mut self, d2: Float64, i: Int):
        if self.full():
            var w = len(self.d2) - 1
            if d2 > self.d2[w] or (d2 == self.d2[w] and i > self.index[w]):
                return
            _ = self.d2.pop()
            _ = self.index.pop()
        # insertion: the lists are short (k)
        var j = len(self.d2)
        self.d2.append(d2)
        self.index.append(i)
        while j > 0 and (
            self.d2[j - 1] > d2
            or (self.d2[j - 1] == d2 and self.index[j - 1] > i)
        ):
            self.d2[j] = self.d2[j - 1]
            self.index[j] = self.index[j - 1]
            j -= 1
        self.d2[j] = d2
        self.index[j] = i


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
    """The point indices, so that each node's points are a contiguous run."""
    var _begin: List[Int]
    """Each node's first position in `_order`."""
    var _end: List[Int]
    """One past each node's last position in `_order`."""
    var _dim: List[Int]
    """Each node's splitting coordinate, or -1 for a leaf."""
    var _split: List[Float64]
    """Each node's splitting value: its left child holds the points at or
    below it."""
    var _left: List[Int]
    """Each inner node's left child."""
    var _right: List[Int]
    """Each inner node's right child."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, points: List[Vector3]):
        """Builds the tree.

        Args:
            points: The points; queries return indices into this list.
        """
        self._points = List[Vector3](copy=points)
        var n = len(points)
        self._order = List[Int](capacity=n)
        for i in range(n):
            self._order.append(i)
        self._begin = List[Int]()
        self._end = List[Int]()
        self._dim = List[Int]()
        self._split = List[Float64]()
        self._left = List[Int]()
        self._right = List[Int]()
        if n > 0:
            _ = self._build(0, n)

    def _new_node(mut self, begin: Int, end: Int) -> Int:
        self._begin.append(begin)
        self._end.append(end)
        self._dim.append(-1)
        self._split.append(0.0)
        self._left.append(-1)
        self._right.append(-1)
        return len(self._begin) - 1

    def _build(mut self, begin: Int, end: Int) -> Int:
        """Builds the subtree over `_order[begin:end]`, returning its root."""
        var node = self._new_node(begin, end)
        if end - begin <= _LEAF_SIZE:
            return node
        # the widest coordinate
        var lo = self._points[self._order[begin]]
        var hi = lo
        for k in range(begin + 1, end):
            var p = self._points[self._order[k]]
            lo = lo.componentwise_min(p)
            hi = hi.componentwise_max(p)
        var extent = hi - lo
        var dim = 0
        if extent.y > extent[dim]:
            dim = 1
        if extent.z > extent[dim]:
            dim = 2
        if not (extent[dim] > 0.0):
            return node  # all points coincide: keep them in one leaf
        # the median along it, by quickselect
        var mid = (begin + end) // 2
        self._select(begin, end, mid, dim)
        var split = self._points[self._order[mid]][dim]
        # the left child gets the points before the median (all <= split),
        # the right the rest (all >= split)
        self._dim[node] = dim
        self._split[node] = split
        var left = self._build(begin, mid)
        var right = self._build(mid, end)
        self._left[node] = left
        self._right[node] = right
        return node

    def _key(self, k: Int, dim: Int) -> Float64:
        return self._points[self._order[k]][dim]

    def _select(mut self, begin: Int, end: Int, nth: Int, dim: Int):
        """Reorders `_order[begin:end]` so that position `nth` holds the
        point that sorting by coordinate `dim` (then index) would put
        there, with no greater point before it and no smaller after."""
        var lo = begin
        var hi = end - 1
        while lo < hi:
            # median of three as the pivot
            var m = (lo + hi) // 2
            if self._less(m, lo, dim):
                self._swap(m, lo)
            if self._less(hi, lo, dim):
                self._swap(hi, lo)
            if self._less(hi, m, dim):
                self._swap(hi, m)
            self._swap(m, hi)  # the pivot to the end
            var store = lo
            for k in range(lo, hi):
                if self._less(k, hi, dim):
                    self._swap(k, store)
                    store += 1
            self._swap(store, hi)
            if store == nth:
                return
            elif store < nth:
                lo = store + 1
            else:
                hi = store - 1

    def _less(self, a: Int, b: Int, dim: Int) -> Bool:
        var ka = self._key(a, dim)
        var kb = self._key(b, dim)
        return ka < kb or (ka == kb and self._order[a] < self._order[b])

    def _swap(mut self, a: Int, b: Int):
        var t = self._order[a]
        self._order[a] = self._order[b]
        self._order[b] = t

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def n_points(self) -> Int:
        """Returns the number of points in the tree.

        Returns:
            The count.
        """
        return len(self._points)

    def _search(self, query: Vector3, mut best: _Candidates):
        if len(self._points) == 0:
            return
        var stack = List[Int]()
        var plane = List[Float64]()
        stack.append(0)
        plane.append(0.0)
        while len(stack) > 0:
            var node = stack.pop()
            var gap2 = plane.pop()
            if best.full() and gap2 > best.worst():
                continue
            if self._dim[node] < 0:
                for k in range(self._begin[node], self._end[node]):
                    var i = self._order[k]
                    best.offer((query - self._points[i]).norm2(), i)
                continue
            var diff = query[self._dim[node]] - self._split[node]
            var near = self._left[node]
            var far = self._right[node]
            if diff > 0.0:
                near = self._right[node]
                far = self._left[node]
            # the far child first on the stack, so the near one is next
            stack.append(far)
            plane.append(max(gap2, diff * diff))
            stack.append(near)
            plane.append(gap2)

    def k_nearest(self, query: Vector3, k: Int) raises -> List[Int]:
        """Returns the `k` points nearest a position, nearest first.

        Args:
            query: The position.
            k: How many points.

        Returns:
            Their indices.

        Raises:
            Error: If `k` exceeds the number of points.
        """
        if k > len(self._points):
            raise Error("k is greater than number of points")
        var best = _Candidates(k)
        if k > 0:
            self._search(query, best)
        return best^.take()

    def k_nearest_neighbors(self, source: Int, k: Int) raises -> List[Int]:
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
            Error: If `k + 1` exceeds the number of points, or `source` is
                out of range.
        """
        if source < 0 or source >= len(self._points):
            raise Error(
                String("k_nearest_neighbors: no point with index ", source)
            )
        if k + 1 > len(self._points):
            raise Error("k+1 is greater than number of points")
        var out = self.k_nearest(self._points[source], k + 1)
        for i in range(len(out)):
            if out[i] == source:
                _ = out.pop(i)
                return out^
        _ = out.pop()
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
            if self._dim[node] < 0:
                for k in range(self._begin[node], self._end[node]):
                    var i = self._order[k]
                    var d2 = (query - self._points[i]).norm2()
                    if d2 < r2:
                        d2s.append(d2)
                        found.append(i)
                continue
            var diff = query[self._dim[node]] - self._split[node]
            if diff <= 0.0 or diff * diff < r2:
                stack.append(self._left[node])
            if diff >= 0.0 or diff * diff < r2:
                stack.append(self._right[node])
        # sort by (distance, index)
        var perm = List[Int](capacity=len(found))
        for i in range(len(found)):
            perm.append(i)
        _sort_by_key(perm, d2s, found)
        var out = List[Int](capacity=len(found))
        for i in perm:
            out.append(found[i])
        return out^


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
