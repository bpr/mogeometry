#!/bin/bash
# Write tests/data/mojodec/reference.txt with MojoDEC (see the header of
# tests/data/mojodec/export.mojo). Run from the repository root:
# pixi run ref-mojodec. It reads the meshes of tests/data/geometry/,
# so run it again after `pixi run -e ref ref-data` changes them.
set -e
ROOT=$(pwd)
MOJODEC=${MOJODEC_PATH:-../MojoDEC}
if [ ! -d "$MOJODEC/mojodec" ]; then
    echo "MojoDEC not found at $MOJODEC (set MOJODEC_PATH)" >&2
    exit 1
fi
echo "MojoDEC: $MOJODEC at $(git -C "$MOJODEC" rev-parse --short HEAD)"
PIXI=${PIXI:-${PIXI_EXE:-pixi}}
cd "$MOJODEC"
"$PIXI" run numojo
"$PIXI" run mojo run -I . -I build "$ROOT/tests/data/mojodec/export.mojo" \
    "$ROOT/tests/data/geometry/reference.txt" \
    "$ROOT/tests/data/mojodec/reference.txt"
echo "wrote tests/data/mojodec/reference.txt"
