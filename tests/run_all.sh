#!/bin/bash
# Run every mogeometry test file. Run from the repository root: pixi run test
# (or `pixi run test tests/test_errors.mojo` for one file).
# MOJO_FLAGS is passed to `mojo run` (e.g. "-D ASSERT=none").
#
# tests/test_properties*.mojo need proptest (a port of Hypothesis), found
# at $PROPTEST_PATH (default: ../proptest, a sibling checkout); they are
# skipped with a warning if proptest isn't there. proptest's example database is off
# unless PROPTEST_DATABASE is set (e.g. to .proptest/examples).
set -e
PROPTEST_PATH=${PROPTEST_PATH:-../proptest}
export PROPTEST_DATABASE=${PROPTEST_DATABASE:-none}
# assert_almost_equal adds a default rtol=1e-5 to atol, so every call must
# pass rtol explicitly (normally rtol=0); see AGENTS.md
python3 - tests/*.mojo <<'EOF'
import re, sys

bad = []
for path in sys.argv[1:]:
    src = open(path).read()
    for m in re.finditer(r"\bassert_almost_equal\(", src):
        depth, i = 1, m.end()
        while depth and i < len(src):
            depth += {"(": 1, ")": -1}.get(src[i], 0)
            i += 1
        if not re.search(r"\brtol\s*=", src[m.end() : i]):
            bad.append(f"{path}:{src.count(chr(10), 0, m.start()) + 1}")
if bad:
    print("assert_almost_equal without an explicit rtol:", file=sys.stderr)
    print("\n".join("  " + b for b in bad), file=sys.stderr)
    sys.exit(1)
EOF
files=("$@")
if [ ${#files[@]} -eq 0 ]; then
    files=(tests/test_*.mojo)
fi
failed=()
for f in "${files[@]}"; do
    echo "=== $f"
    if [[ $f == tests/test_properties*.mojo ]]; then
        if [ ! -d "$PROPTEST_PATH/proptest" ]; then
            echo "warning: skipping $f: proptest not found at $PROPTEST_PATH (set PROPTEST_PATH)" >&2
            continue
        fi
        mojo run $MOJO_FLAGS -I . -I "$PROPTEST_PATH" "$f" || failed+=("$f")
    else
        mojo run $MOJO_FLAGS -I . "$f" || failed+=("$f")
    fi
done
if [ ${#failed[@]} -gt 0 ]; then
    echo "FAILED: ${failed[*]}"
    exit 1
fi
echo "All test files passed."
