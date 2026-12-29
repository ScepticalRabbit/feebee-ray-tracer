# Feebee Developer Guide

## Developer Installation

### Prerequisites

- [Zig 0.17.1](https://ziglang.org/download/)
- Python 3.11 or later
- A C/C++ compiler (for building `tinybvh` and the Cython extension)

### Zig Setup

Clone the repository and verify the Zig build fetches dependencies cleanly:

```shell
zig build test-unit
zig build demos-check
```

Builds default to `f64` precision with SIMD enabled. See `zig build --help` for all targets and options (`-Dprecision=f32|f64`, `-Dsimd=on|off`, `-Dsimd-vector-width=...`, `-Dsimd-leaf=...`, `-Dsimd-newton=...`, `-Dsimd-packet=...`, `-Dsimd-tex=...`, `-Dsimd-bvh-build=...`).

### Python Bindings Setup

Create a virtual environment and install the package with development dependencies:

```shell
python -m pip install setuptools wheel Cython numpy pytest ../lagobind
python -m pip install --no-build-isolation -e .
```

After changing Zig code exposed through the Python bindings, rerun the editable install to rebuild `c_feebee`. After changing the C ABI in `src/feebee/zig/c_feebee.zig`, regenerate the header and Cython declarations with:

```shell
lagobind gen
```

## Developer Zig Fork with Luca/Lagomath

Feebee depends on [luca-render][luca], which in turn depends on [lagomath][lagomath]. Feebee must access `lagomath` through `luca` rather than declaring a direct `lagomath` dependency in `build.zig.zon`.

When developing across local checkouts of `luca-render` and `lagomath`, place them as sibling directories alongside `feebee-ray-tracer`:

```text
../feebee-ray-tracer
../luca-render
../lagomath
```

Use `./zigdev.sh` from the repository root to verify both sibling checkouts exist and forward `--fork` overrides to `zig build`:

```shell
./zigdev.sh test-unit
./zigdev.sh demo00-quickstart -Doptimize=ReleaseFast
```

Equivalently, you can pass the forks directly to `zig build`:

```shell
zig build --fork=../lagomath --fork=../luca-render test-unit -Doptimize=Debug -Dprecision=f64 -Dsimd=on
```

To build the Python package against local forks, set `FEEBEE_ZIG_FORKS` before running `pip install` or `pytest`.

## Testing

### Zig Test Suites

| Command | Suite | What It Tests |
| --- | --- | --- |
| `zig build test-unit` | `src/test_unit.zig` | Native unit and smoke tests covering core geometry, BVH, intersections, materials, camera, and rendering helpers. Runs in both `f64` and `f32` in CI. |
| `zig build test-verif -Doptimize=ReleaseSafe` | `src/test_verif.zig` | Focused analytic verification suite for `.ray_cast` mode and intersection kernels (`A1 element solver`, `A2 lens reprojection`, `B silhouette and edge crossings`, `A1 and C material reprojection`, `E visibility`, `F production strip folds`, `distortion roundtrip`, and `distortion oracle`). Requires `f64` and `simd=on`. |
| `zig build test-basic -Doptimize=ReleaseSafe` | `src/test_basic.zig` | Basic `.ray_cast` regression suite (`oneelem`, `twoshapes`, `featurezoo`, `shaderpipe`) compared against Feebee's FIMG reference renders in `gold/basic_feebee/`. |
| `zig build test-fast -Doptimize=ReleaseSafe` | `src/test_fast_parity.zig` | Fast C++ Feebee parity suite comparing Zig renders against fast-resolution C++ reference renders. |
| `zig build test-full -Doptimize=ReleaseSafe` | `src/test_full_parity.zig` | Full-resolution C++ Feebee parity suite comparing Zig renders against full-resolution C++ reference renders. |
| `zig build test` | All Zig suites | Runs all five Zig test suites listed above. |

### Formatting and Demo Checks

```shell
zig fmt --check build.zig build.zig.zon src
zig build demos-check -Doptimize=Debug -Dprecision=f64 -Dsimd=on
zig build demos-check -Doptimize=Debug -Dprecision=f32 -Dsimd=on
zig build demos-check -Doptimize=Debug -Dprecision=f32 -Dsimd=off
```

### Regenerating Basic Gold References

The basic suite uses Riley's `data/edge/` and `texture/speck128_*` inputs. To generate a fresh candidate reference set without overwriting tracked gold files, write to a new output directory:

```shell
zig build -j1 gen-gold-basic -Dprecision=f64 -Dsimd=on -- gold/basic_feebee_new
```

The generator writes an FIMG file and a local TIFF preview for each reference. Track the FIMG files in `gold/basic_feebee/` only after reviewing differences.

### Python Parity and API Tests

After installing the Python package (or the built wheel), run the pytest suite from the repository root:

```shell
python -m pytest src/feebee/pytests -s
```

[src/feebee/pytests/test_feebee.py](../src/feebee/pytests/test_feebee.py) builds and runs all nine Zig demos (`demo00_quickstart` through `demo08_ray_cast`) with `-Doptimize=ReleaseFast -Dprecision=f64 -Dsimd=on`, caches the rendered outputs in pytest's cache, runs each matching Python demo in `feebee.pydemos`, and asserts byte-for-byte equality of every output image. It also checks that invalid camera dimensions raise `RuntimeError("InvalidDimensions")`.

Set `FEEBEE_FORCE_ZIG_RENDER=1` to bypass the pytest render cache and force a fresh Zig demo run.

[luca]: https://github.com/Computer-Aided-Validation-Laboratory/luca-render
[lagomath]: https://github.com/Computer-Aided-Validation-Laboratory/lagomath
