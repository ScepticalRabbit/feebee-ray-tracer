#!/usr/bin/env bash
set -euo pipefail

# Build bench-bvh once in ReleaseFast and run all runtime BVH combinations.
# Usage: ./scripts/bench_bvh_matrix.sh [extra bench-bvh args...]

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$root"

./zigdev.sh install-bench-bvh -Doptimize=ReleaseFast

echo "========================================================================"
echo "bench-bvh: backend=tinybvh (tri3 only)"
echo "========================================================================"
./zig-out/bin/bench-bvh --bvh-backend tinybvh --elem tri3 "$@"

for backend in classic tinycurve; do
    echo "========================================================================"
    echo "bench-bvh: backend=${backend} aabb-strat=expand"
    echo "========================================================================"
    ./zig-out/bin/bench-bvh --bvh-backend "${backend}" --aabb-strat expand "$@"

    for subdivs in 0 1 2; do
        echo "========================================================================"
        echo "bench-bvh: backend=${backend} aabb-strat=bezier bezier-subdivs=${subdivs}"
        echo "========================================================================"
        ./zig-out/bin/bench-bvh \
            --bvh-backend "${backend}" \
            --aabb-strat bezier \
            --bezier-subdivs "${subdivs}" \
            "$@"
    done
done
