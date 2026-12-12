#!/bin/bash
# Times mogeometry against geometry-central, stage by stage, on the same
# inputs (benchmarks/bench_vs_geometry_central.mojo describes them).
#
#   pixi run -e gcbench bench-gc-build   # compile geometry-central's side
#   pixi run bench-gc [args]             # run both, print the medians
#
# `build` compiles geometry-central (at $GEOMETRY_CENTRAL_PATH, default
# ../../c++/geometry-central) with the flags of its own release test build,
# -O3 -march=native -DNDEBUG, twice: with Eigen's solvers (no SuiteSparse,
# as the reference drivers build it) into build/bench/gc-eigen, and with
# SuiteSparse (CHOLMOD and UMFPACK, as its CMake builds it when it finds
# SuiteSparse) into build/bench/gc-suitesparse.
#
# `run` builds the Mojo side (-D ASSERT=none) into build/bench/mogeometry,
# then runs the three programs in turn $BENCH_RUNS times (default 3) with
# the arguments given (--torus-faces N, --exact-faces N, --points N,
# --exact-files, mesh files), and prints each stage's median and the
# ratios. Everything runs on one thread (geometry-central is serial; molina
# and the BLAS under CHOLMOD are not) unless BENCH_THREADS=1 is set.
set -e
OUT=build/bench
mkdir -p $OUT

build() {
    GC=${GEOMETRY_CENTRAL_PATH:-../../c++/geometry-central}
    if [ ! -d "$GC/include/geometrycentral" ]; then
        echo "geometry-central not found at $GC (set GEOMETRY_CENTRAL_PATH)" >&2
        exit 1
    fi
    echo "geometry-central: $GC at $(git -C "$GC" rev-parse --short HEAD)"
    CXX=${CXX:-$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-c++}
    HAPPLY="$GC/deps/happly"
    [ -f "$HAPPLY/happly.h" ] || HAPPLY=build/ref/happly
    if [ ! -f "$HAPPLY/happly.h" ]; then
        echo "happly not found: run pixi run -e ref ref-data meshio first" >&2
        exit 1
    fi
    FLAGS="-O3 -march=native -DNDEBUG -std=c++17 -pthread -I$GC/include -I$CONDA_PREFIX/include/eigen3 -I$HAPPLY -I$GC/deps/nanort/include -I$GC/deps/nanoflann/include"
    S=$GC/src/surface
    P=$GC/src/pointcloud
    N=$GC/src/numerical
    U=$GC/src/utilities
    SOURCES="$S/surface_mesh.cpp $S/manifold_surface_mesh.cpp $U/disjoint_sets.cpp
        $S/base_geometry_interface.cpp $S/intrinsic_geometry_interface.cpp
        $S/extrinsic_geometry_interface.cpp $S/embedded_geometry_interface.cpp
        $S/edge_length_geometry.cpp $S/vertex_position_geometry.cpp
        $S/heat_method_distance.cpp $S/intrinsic_mollification.cpp $S/simple_idt.cpp
        $S/tufted_laplacian.cpp $S/trace_geodesic.cpp $S/surface_point.cpp
        $S/fast_marching_method.cpp $S/barycentric_vector.cpp $S/exact_geodesics.cpp $S/exact_geodesic_helpers.cpp
        $S/simple_polygon_mesh.cpp $S/meshio.cpp $S/surface_mesh_factories.cpp
        $S/mesh_ray_tracer.cpp
        $P/point_cloud.cpp $P/point_position_geometry.cpp $P/neighborhoods.cpp
        $P/local_triangulation.cpp $P/point_cloud_heat_solver.cpp $U/knn.cpp
        $N/positive_definite_solvers.cpp $N/linear_algebra_utilities.cpp
        $N/linear_solvers.cpp $N/square_solvers.cpp $N/qr_solvers.cpp
        $U/utilities.cpp $U/elementary_geometry.cpp
        benchmarks/geometry_central/bench_vs_geometry_central.cpp"
    compile() {  # variant, extra flags, extra sources, libraries
        local dir=$OUT/obj-$1
        mkdir -p $dir
        echo "compiling gc-$1"
        printf '%s\n' $SOURCES $3 | xargs -P "$(nproc)" -I{} sh -c \
            'f={}; $0 $1 -c "$f" -o "$2/$(basename "$f" .cpp).o"' \
            "$CXX" "$FLAGS $2" "$dir"
        $CXX $dir/*.o -o $OUT/gc-$1 -pthread -Wl,-rpath,$CONDA_PREFIX/lib -L$CONDA_PREFIX/lib $4
        echo "built $OUT/gc-$1"
    }
    compile eigen "" "" ""
    if [ -f "$CONDA_PREFIX/include/suitesparse/cholmod.h" ]; then
        compile suitesparse "-DGC_HAVE_SUITESPARSE -I$CONDA_PREFIX/include/suitesparse" \
            "$N/suitesparse_utilities.cpp" \
            "-lspqr -lumfpack -lcholmod -lamd -lcolamd -lsuitesparseconfig"
    else
        echo "no SuiteSparse in this environment: built gc-eigen only (use -e gcbench)"
    fi
}

run() {
    if [ ! -x $OUT/gc-eigen ]; then
        echo "build geometry-central's side first: pixi run -e gcbench bench-gc-build" >&2
        exit 1
    fi
    echo "building the Mojo side"
    mojo build -D ASSERT=none -I . benchmarks/bench_vs_geometry_central.mojo -o $OUT/mogeometry
    if [ -z "$BENCH_THREADS" ]; then
        export MOLINA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    fi
    PROGRAMS="mogeometry gc-eigen"
    [ -x $OUT/gc-suitesparse ] && PROGRAMS="$PROGRAMS gc-suitesparse"
    RUNS=${BENCH_RUNS:-3}
    LOG=$OUT/times.tsv
    : > $LOG
    for r in $(seq 1 $RUNS); do
        for p in $PROGRAMS; do
            echo "run $r of $RUNS: $p $*" >&2
            $OUT/$p "$@" 2>/dev/null | awk -v p=$p -F'\t' 'NF == 3 { print p "\t" $0 }' >> $LOG
        done
    done
    python3 benchmarks/bench_vs_geometry_central_table.py $LOG $PROGRAMS
}

case "$1" in
    build) build ;;
    run) shift; run "$@" ;;
    *) echo "usage: $0 build | run [args]" >&2; exit 1 ;;
esac
