#!/bin/bash
# Build the reference drivers against geometry-central and write their data.
# Run from the repository root: pixi run -e ref ref-data [AREA ...]
# (every area if none is named).
# Each tests/data/<area>/reference.cpp is compiled (with whatever
# geometry-central sources it needs, listed in SOURCES below) and run with
# its output going to tests/data/<area>/reference.txt. Each driver gets
# the geometry-central path as its argument (for the test meshes there).
set -e
GC=${GEOMETRY_CENTRAL_PATH:-../../c++/geometry-central}
if [ ! -d "$GC/include/geometrycentral" ]; then
    echo "geometry-central not found at $GC (set GEOMETRY_CENTRAL_PATH)" >&2
    exit 1
fi
echo "geometry-central: $GC at $(git -C "$GC" rev-parse --short HEAD)"
CXX=${CXX:-$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-c++}
mkdir -p build/ref/happly
# happly (geometry-central's PLY reader) is a git submodule of
# geometry-central; if that checkout lacks it, fetch the commit it pins
HAPPLY="$GC/deps/happly"
if [ ! -f "$HAPPLY/happly.h" ]; then
    HAPPLY=build/ref/happly
    REV=$(git -C "$GC" ls-tree HEAD deps/happly | awk '{print $3}')
    if [ ! -f "$HAPPLY/happly.h" ] || [ "$(cat "$HAPPLY/rev" 2>/dev/null)" != "$REV" ]; then
        echo "fetching happly $REV"
        curl -sSfL -o "$HAPPLY/happly.h" "https://raw.githubusercontent.com/nmwsharp/happly/$REV/happly.h"
        echo "$REV" > "$HAPPLY/rev"
    fi
fi
# -ffp-contract=off: no fused multiply-adds, so the reference rounds every
# operation as the C++ is written
FLAGS="-O2 -std=c++17 -pthread -ffp-contract=off -I$GC/include -I$CONDA_PREFIX/include/eigen3 -I$HAPPLY -I$GC/deps/nanort/include -I$GC/deps/nanoflann/include"

S=$GC/src/surface
MESH="$S/surface_mesh.cpp $S/manifold_surface_mesh.cpp $GC/src/utilities/disjoint_sets.cpp"
GEOMETRY="$S/base_geometry_interface.cpp $S/intrinsic_geometry_interface.cpp $S/extrinsic_geometry_interface.cpp $S/embedded_geometry_interface.cpp $S/edge_length_geometry.cpp $S/vertex_position_geometry.cpp"
declare -A SOURCES=(
    [utilities]="$GC/src/utilities/elementary_geometry.cpp $GC/src/utilities/quaternion.cpp $GC/src/utilities/tri_tri_intersect.cpp"
    [surface]="$MESH"
    [mutation]="$MESH"
    [general_surface_mesh]="$MESH"
    [meshio]="$MESH $GEOMETRY $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [geometry]="$MESH $GEOMETRY $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [distance]="$MESH $GEOMETRY $S/heat_method_distance.cpp $S/intrinsic_mollification.cpp $S/simple_idt.cpp $S/tufted_laplacian.cpp $GC/src/numerical/positive_definite_solvers.cpp $GC/src/numerical/linear_algebra_utilities.cpp $GC/src/numerical/linear_solvers.cpp $GC/src/numerical/square_solvers.cpp $GC/src/numerical/qr_solvers.cpp $GC/src/utilities/elementary_geometry.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [direction_fields]="$MESH $GEOMETRY $S/direction_fields.cpp $GC/src/numerical/eigenproblem_solvers.cpp $GC/src/numerical/positive_definite_solvers.cpp $GC/src/numerical/linear_algebra_utilities.cpp $GC/src/numerical/linear_solvers.cpp $GC/src/numerical/square_solvers.cpp $GC/src/numerical/qr_solvers.cpp $GC/src/utilities/elementary_geometry.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [fast_marching]="$MESH $GEOMETRY $S/fast_marching_method.cpp $S/barycentric_vector.cpp $S/surface_point.cpp $GC/src/utilities/elementary_geometry.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [signed_heat]="$MESH $GEOMETRY $S/signed_heat_method.cpp $S/barycentric_vector.cpp $S/surface_point.cpp $GC/src/numerical/positive_definite_solvers.cpp $GC/src/numerical/linear_algebra_utilities.cpp $GC/src/numerical/linear_solvers.cpp $GC/src/numerical/square_solvers.cpp $GC/src/numerical/qr_solvers.cpp $GC/src/utilities/elementary_geometry.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [trace_geodesic]="$MESH $GEOMETRY $S/trace_geodesic.cpp $S/surface_point.cpp $GC/src/numerical/positive_definite_solvers.cpp $GC/src/numerical/linear_algebra_utilities.cpp $GC/src/numerical/linear_solvers.cpp $GC/src/numerical/square_solvers.cpp $GC/src/numerical/qr_solvers.cpp $GC/src/utilities/elementary_geometry.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [vector_heat]="$MESH $GEOMETRY $S/vector_heat_method.cpp $S/heat_method_distance.cpp $S/intrinsic_mollification.cpp $S/simple_idt.cpp $S/tufted_laplacian.cpp $S/trace_geodesic.cpp $GC/src/numerical/positive_definite_solvers.cpp $GC/src/numerical/linear_algebra_utilities.cpp $GC/src/numerical/linear_solvers.cpp $GC/src/numerical/square_solvers.cpp $GC/src/numerical/qr_solvers.cpp $GC/src/utilities/elementary_geometry.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [exact_geodesics]="$MESH $GEOMETRY $S/exact_geodesics.cpp $S/exact_geodesic_helpers.cpp $S/surface_point.cpp $GC/src/utilities/elementary_geometry.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [exact_polyhedral_geodesics]="$MESH $GEOMETRY $S/exact_polyhedral_geodesics.cpp $GC/src/utilities/elementary_geometry.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [bff]="$MESH $GEOMETRY $S/boundary_first_flattening.cpp $GC/src/numerical/positive_definite_solvers.cpp $GC/src/numerical/linear_algebra_utilities.cpp $GC/src/numerical/linear_solvers.cpp $GC/src/numerical/square_solvers.cpp $GC/src/numerical/qr_solvers.cpp $GC/src/utilities/elementary_geometry.cpp"
    [uniformize]="$MESH $GEOMETRY $S/uniformize.cpp $S/parameterize.cpp $S/simple_idt.cpp $GC/src/numerical/positive_definite_solvers.cpp $GC/src/numerical/linear_algebra_utilities.cpp $GC/src/numerical/linear_solvers.cpp $GC/src/numerical/square_solvers.cpp $GC/src/numerical/qr_solvers.cpp $GC/src/utilities/elementary_geometry.cpp"
    [marching_triangles]="$MESH $GEOMETRY $S/marching_triangles.cpp $S/barycentric_vector.cpp $S/surface_point.cpp $GC/src/utilities/elementary_geometry.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [mesh_graph_algorithms]="$MESH $GEOMETRY $S/mesh_graph_algorithms.cpp $GC/src/utilities/elementary_geometry.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [polygon_mesh_heat_solver]="$MESH $GEOMETRY $S/polygon_mesh_heat_solver.cpp $GC/src/numerical/positive_definite_solvers.cpp $GC/src/numerical/linear_algebra_utilities.cpp $GC/src/numerical/linear_solvers.cpp $GC/src/numerical/square_solvers.cpp $GC/src/numerical/qr_solvers.cpp $GC/src/utilities/elementary_geometry.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [surface_centers]="$MESH $GEOMETRY $S/surface_centers.cpp $S/vector_heat_method.cpp $S/trace_geodesic.cpp $S/surface_point.cpp $S/heat_method_distance.cpp $S/intrinsic_mollification.cpp $S/simple_idt.cpp $S/tufted_laplacian.cpp $GC/src/numerical/positive_definite_solvers.cpp $GC/src/numerical/linear_algebra_utilities.cpp $GC/src/numerical/linear_solvers.cpp $GC/src/numerical/square_solvers.cpp $GC/src/numerical/qr_solvers.cpp $GC/src/utilities/elementary_geometry.cpp $GC/src/utilities/utilities.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [stripe_patterns]="$MESH $GEOMETRY $S/stripe_patterns.cpp $S/direction_fields.cpp $GC/src/numerical/eigenproblem_solvers.cpp $GC/src/numerical/positive_definite_solvers.cpp $GC/src/numerical/linear_algebra_utilities.cpp $GC/src/numerical/linear_solvers.cpp $GC/src/numerical/square_solvers.cpp $GC/src/numerical/qr_solvers.cpp $GC/src/utilities/elementary_geometry.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [mesh_ray_tracer]="$MESH $GEOMETRY $GC/src/utilities/elementary_geometry.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [quadric_error_simplification]="$MESH $GEOMETRY $S/mutation_manager.cpp $S/subdivide.cpp $GC/src/utilities/elementary_geometry.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [remeshing]="$MESH $GEOMETRY $S/remeshing.cpp $S/mutation_manager.cpp $GC/src/utilities/elementary_geometry.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [signpost_intrinsic_triangulation]="$MESH $GEOMETRY $S/intrinsic_triangulation.cpp $S/signpost_intrinsic_triangulation.cpp $S/common_subdivision.cpp $S/normal_coordinates.cpp $S/surface_point.cpp $S/mesh_graph_algorithms.cpp $GC/src/utilities/elementary_geometry.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [geodesic_centroidal_voronoi_tessellation]="$MESH $GEOMETRY $S/vector_heat_method.cpp $S/intrinsic_mollification.cpp $S/simple_idt.cpp $GC/src/numerical/positive_definite_solvers.cpp $GC/src/numerical/linear_algebra_utilities.cpp $GC/src/numerical/linear_solvers.cpp $GC/src/numerical/square_solvers.cpp $GC/src/numerical/qr_solvers.cpp $GC/src/utilities/utilities.cpp $S/intrinsic_triangulation.cpp $S/signpost_intrinsic_triangulation.cpp $S/common_subdivision.cpp $S/normal_coordinates.cpp $S/surface_point.cpp $S/mesh_graph_algorithms.cpp $GC/src/utilities/elementary_geometry.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [embed_convex]="$MESH $GEOMETRY $S/integer_coordinates_intrinsic_triangulation.cpp $S/intrinsic_triangulation.cpp $S/signpost_intrinsic_triangulation.cpp $S/trace_geodesic.cpp $S/common_subdivision.cpp $S/normal_coordinates.cpp $S/intrinsic_mollification.cpp $S/surface_point.cpp $S/mesh_graph_algorithms.cpp $S/simple_idt.cpp $GC/src/numerical/linear_algebra_utilities.cpp $GC/src/numerical/linear_solvers.cpp $GC/src/numerical/square_solvers.cpp $GC/src/numerical/positive_definite_solvers.cpp $GC/src/numerical/qr_solvers.cpp $GC/src/utilities/elementary_geometry.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [flip_geodesics]="$MESH $GEOMETRY $S/flip_geodesics.cpp $S/intrinsic_triangulation.cpp $S/signpost_intrinsic_triangulation.cpp $S/common_subdivision.cpp $S/normal_coordinates.cpp $S/surface_point.cpp $S/mesh_graph_algorithms.cpp $GC/src/utilities/elementary_geometry.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [integer_coordinates_intrinsic_triangulation]="$MESH $GEOMETRY $S/transfer_functions.cpp $GC/src/numerical/linear_algebra_utilities.cpp $GC/src/numerical/linear_solvers.cpp $GC/src/numerical/square_solvers.cpp $GC/src/numerical/positive_definite_solvers.cpp $GC/src/numerical/qr_solvers.cpp $S/intrinsic_triangulation.cpp $S/integer_coordinates_intrinsic_triangulation.cpp $S/signpost_intrinsic_triangulation.cpp $S/common_subdivision.cpp $S/normal_coordinates.cpp $S/intrinsic_mollification.cpp $S/surface_point.cpp $S/mesh_graph_algorithms.cpp $GC/src/utilities/elementary_geometry.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [surgery]="$MESH $GEOMETRY $S/surgery.cpp $GC/src/utilities/elementary_geometry.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [subdivide]="$MESH $GEOMETRY $S/subdivide.cpp $S/mutation_manager.cpp $GC/src/utilities/elementary_geometry.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [point_cloud]="$MESH $GEOMETRY $GC/src/pointcloud/point_cloud.cpp $GC/src/pointcloud/point_position_geometry.cpp $GC/src/pointcloud/point_position_normal_geometry.cpp $GC/src/pointcloud/neighborhoods.cpp $GC/src/pointcloud/local_triangulation.cpp $GC/src/pointcloud/point_cloud_heat_solver.cpp $GC/src/pointcloud/point_cloud_io.cpp $GC/src/utilities/knn.cpp $S/heat_method_distance.cpp $S/intrinsic_mollification.cpp $S/simple_idt.cpp $S/tufted_laplacian.cpp $S/trace_geodesic.cpp $S/surface_point.cpp $GC/src/numerical/positive_definite_solvers.cpp $GC/src/numerical/linear_algebra_utilities.cpp $GC/src/numerical/linear_solvers.cpp $GC/src/numerical/square_solvers.cpp $GC/src/numerical/qr_solvers.cpp $GC/src/utilities/utilities.cpp $GC/src/utilities/elementary_geometry.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [rich_surface_mesh_data]="$MESH $GEOMETRY $S/rich_surface_mesh_data.cpp $GC/src/utilities/elementary_geometry.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
    [manager]="$MESH $GEOMETRY $S/mutation_manager.cpp $GC/src/utilities/elementary_geometry.cpp $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp $S/mesh_ray_tracer.cpp"
)
mkdir -p tests/data/meshio/files tests/data/rich_surface_mesh_data/files tests/data/point_cloud/files
AREAS=("$@")
[ ${#AREAS[@]} -eq 0 ] && AREAS=("${!SOURCES[@]}")
for area in "${AREAS[@]}"; do
    $CXX $FLAGS "tests/data/$area/reference.cpp" ${SOURCES[$area]} -o "build/ref/$area"
    "build/ref/$area" "$GC" > "tests/data/$area/reference.txt"
    echo "wrote tests/data/$area/reference.txt"
done
