"""Provides the small building blocks that meshes and algorithms share.

This is geometry-central's `utilities/` directory: small vectors
(`Vector2`, `Vector3`), quaternions, elementary geometry (with
triangle-triangle intersection, and polygons split into triangles by
ear clipping), disjoint sets, the element handles
and data containers of meshes (with traits naming the arithmetic
operators their values have, `Addable`, ...), and number and file
parsing; and, from its `numerical/`, complex systems in real
form (`ComplexTriplets`).
"""

from mogeometry.utilities.arithmetic import (
    Addable,
    Andable,
    FloorDivable,
    Invertable,
    LeftShiftable,
    Modable,
    Multipliable,
    Negatable,
    Orable,
    RightShiftable,
    Scalable,
    Subtractable,
    TrueDivable,
    Xorable,
)
from mogeometry.utilities.disjoint_sets import DisjointSets, MarkedDisjointSets
from mogeometry.utilities.element import (
    INVALID_IND,
    MESH_CHECKS,
    MESH_INDEX,
    ElementHandle,
    ElementKind,
    ElementMesh,
    MeshElement,
    MeshTag,
)
from mogeometry.utilities.elementary_geometry import (
    RayRayIntersectionResult2D,
    RaySegmentIntersectionResult2D,
    SegmentSegmentIntersectionResult2D,
    in_circle_test,
    layout_triangle_vertex,
    point_line_segment_distance,
    point_line_segment_nearest_location,
    ray_ray_intersection,
    ray_segment_intersection,
    segment_segment_intersection,
    tet_fourth_point,
    triangle_area,
    triangle_is_valid,
)
from mogeometry.utilities.knn import NearestNeighborFinder
from mogeometry.utilities.linear_algebra_utilities import (
    CholeskyOrLU,
    ComplexTriplets,
    complex_to_real,
    complexify,
    real_to_complex,
)
from mogeometry.utilities.mesh_data import MeshData
from mogeometry.utilities.ply import (
    PlyData,
    PlyElement,
    PlyFormat,
    PlyMesh,
    PlyProperty,
    read_ply,
)
from mogeometry.utilities.polygon_triangulation import triangulate_polygon
from mogeometry.utilities.quaternion import Quaternion
from mogeometry.utilities.scan import ByteReader, read_file_bytes, write_float
from mogeometry.utilities.tri_tri_intersect import (
    TriTriIntersectionResult3D,
    tri_tri_intersection,
)
from mogeometry.utilities.utilities import (
    PI,
    RandomGenerator,
    clamp,
    discrete_cumulative,
    fmax,
    fmin,
    libm_exp,
    libm_fmod,
    libm_pow,
    regularize_angle,
)
from mogeometry.utilities.vector2 import Vector2
from mogeometry.utilities.vector3 import TangentBasis, Vector3
