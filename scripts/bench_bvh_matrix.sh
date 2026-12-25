#!/usr/bin/env bash
set -euo pipefail

# Build bench-geom once in ReleaseFast and run all runtime BVH combinations.
# Usage: ./scripts/bench_bvh_matrix.sh [extra bench-geom args...]

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$root"

./zigdev.sh install-bench-geom -Doptimize=ReleaseFast

echo "========================================================================"
echo "bench-geom: backend=tinybvh (tri3 only)"
echo "========================================================================"
./zig-out/bin/bench-geom --bvh-backend tinybvh --elem tri3 "$@"

for backend in classic tinycurve; do
    echo "========================================================================"
    echo "bench-geom: backend=${backend} aabb-strat=expand"
    echo "========================================================================"
    ./zig-out/bin/bench-geom --bvh-backend "${backend}" --aabb-strat expand "$@"

    for subdivs in 0 1 2; do
        echo "========================================================================"
        echo "bench-geom: backend=${backend} aabb-strat=bezier bezier-subdivs=${subdivs}"
        echo "========================================================================"
        ./zig-out/bin/bench-geom \
            --bvh-backend "${backend}" \
            --aabb-strat bezier \
            --bezier-subdivs "${subdivs}" \
            "$@"
    done
done
