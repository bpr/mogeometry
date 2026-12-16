# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Not in geometry-central (which is serial).
# ===----------------------------------------------------------------------=== #
"""Helpers for the parallel loops (`molina.parallel.parallel_ranges`):
list storage and values as untracked pointers, which the loops' bodies
capture, per-chunk flags, and the exclusive scan that turns per-chunk
counts into offsets.

A loop that compacts or numbers elements in order runs twice over the
same chunks (`parallel_ranges` splits `n` the same way each time): the
first pass counts per chunk, `exclusive_scan` turns the counts into each
chunk's first offset, and the second pass writes from there, so the
result is the serial loop's.

Examples:

```mojo
var counts = List[Int](length=num_chunks(n, 1000), fill=0)
var cp = mut_ptr(counts)

def count(chunk: Int, lo: Int, hi: Int) {cp}:
    ...  # cp[unsafe_offset=chunk] = how many in lo..hi

parallel_ranges(n, 1000, count)
var total = exclusive_scan(counts)  # counts[c]: chunk c's first offset
```
"""


@always_inline
def imm_ptr[
    T: Copyable & Deinitable
](list: List[T]) -> Pointer[T, ImmUntrackedOrigin]:
    """Returns a list's storage, for parallel loops to read.

    Parameters:
        T: The element type.

    Args:
        list: The list; it must outlive the loops and not be resized.

    Returns:
        A pointer to its first element.
    """
    return list.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()


@always_inline
def mut_ptr[
    T: Copyable & Deinitable
](mut list: List[T]) -> Pointer[T, MutUntrackedOrigin]:
    """Returns a list's storage, for parallel loops to write (each chunk
    its own entries).

    Parameters:
        T: The element type.

    Args:
        list: The list; it must outlive the loops and not be resized.

    Returns:
        A pointer to its first element.
    """
    return list.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()


@always_inline
def imm_ptr_to[T: AnyType](value: T) -> Pointer[T, ImmUntrackedOrigin]:
    """Returns a pointer to a value (a mesh, a container), for parallel
    loops to read.

    Parameters:
        T: The value's type.

    Args:
        value: The value; it must outlive the loops and not change during
            them.

    Returns:
        A pointer to it.
    """
    return Pointer(to=value).unsafe_origin_cast[ImmUntrackedOrigin]()


def any_true(flags: List[Bool]) -> Bool:
    """Returns whether any flag is set (the per-chunk flags of a loop
    whose body found a problem it cannot raise).

    Args:
        flags: The flags.

    Returns:
        True if one is.
    """
    for f in flags:
        if f:
            return True
    return False


def exclusive_scan(mut counts: List[Int]) -> Int:
    """Replaces each count by the sum of those before it.

    Args:
        counts: The counts, in order.

    Returns:
        The sum of all of them.
    """
    var total = 0
    for i in range(len(counts)):
        var c = counts[i]
        counts[i] = total
        total += c
    return total
