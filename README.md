<h1 align="center">Feebee</h1>

<p align="center"><strong>A native Zig ray tracer for scientific camera simulation and digital image correlation.</strong></p>

<p align="center">
  <a href="https://ziglang.org/download/"><img src="https://img.shields.io/badge/Zig-0.17.1-F7A41D?logo=zig&logoColor=white" alt="Zig version"></a>
  <a href="https://github.com/ScepticalRabbit/feebee-ray-tracer/actions/workflows/zig-tests.yaml"><img src="https://img.shields.io/github/actions/workflow/status/ScepticalRabbit/feebee-ray-tracer/zig-tests.yaml?branch=main&label=zig-tests" alt="Zig Tests"></a>
  <a href="https://github.com/ScepticalRabbit/feebee-ray-tracer/blob/main/LICENSE"><img src="https://img.shields.io/github/license/ScepticalRabbit/feebee-ray-tracer" alt="MIT license"></a>
</p>

Feebee is an experimental open-source ray tracer written in Zig for scientific camera simulation and digital image correlation (DIC). It is a native Zig translation and performance-oriented redesign of the C++ Feebee ray tracer in `pyvale`, supporting higher-order finite element surfaces (`tri3`, `tri6`, `quad4`, `quad8`, and `quad9`), physically based materials and nested refraction, speckle texturing with B-spline interpolation, multi-frame deformation, and stereo/thin-lens camera models.

Feebee's Zig core uses `comptime` specialisation, SIMD with `@Vector`, and multi-threaded BVH construction and rendering to keep the ray-tracing pipeline fast and explicit.

## Quick start: Zig

Feebee uses [Zig 0.17.1](https://ziglang.org/download/). Clone the repository,
then run the smallest demo from the repository root:

```shell
zig build demo00-quickstart
```

Place a [Luca][luca] checkout at `../luca-render`. Zig fetches Luca’s pinned
[Lagomath][lagomath] dependency automatically. Builds default to `f64` with SIMD enabled. Add
`-Doptimize=ReleaseFast` for faster rendering, or see `zig build --help` for
more options.

Renders are written to `out/`. Run the unit test suite with:

```shell
zig build test-unit
```

### Local dependency development

When developing alongside local checkouts of `../luca-render` and
`../lagomath`, use the helper script which forwards `--fork` overrides to
`zig build`:

```shell
./zigdev.sh test-unit
./zigdev.sh demo00-quickstart -Doptimize=ReleaseFast
```

## Quick start for Python

The Python package uses Python 3.11 or later, a C compiler, and the same Zig
toolchain and Luca checkout as the Zig build. With [Lagobind][lagobind] checked
out at `../lagobind`, install from the repository root in a virtual environment.

```shell
python -m pip install setuptools wheel Cython numpy pytest ../lagobind
python -m pip install --no-build-isolation -e .
python -m feebee.pydemos.demo00_quickstart
```

Use `feebee.render_triangles` to render NumPy-compatible triangle vertices and
RGB colors. Set `Camera(mode="ray_cast")` to use ray casting. Use
`feebee.render_scene` for exported scene directories such as those in
`data/fast`, which include higher-order elements, textures, materials, and
multi-frame camera simulations.

## Demos

Run the commands from the repository root. Zig writes to `out/` and Python
writes to `out_python/`. Python demos accept `--output-dir`. Scene-based demos
also accept `--data-dir`.

| Zig | Python | Scene |
| --- | --- | --- |
| `zig build demo00-quickstart` | `python -m feebee.pydemos.demo00_quickstart` | Basic triangle quickstart demo. |
| `zig build demo01-basic-scene -Doptimize=ReleaseFast` | `python -m feebee.pydemos.demo01_basic_scene` | Plate-with-hole scene demo. |
| `zig build demo02-element-types -Doptimize=ReleaseFast` | `python -m feebee.pydemos.demo02_element_types` | All five supported element types (`tri3`, `tri6`, `quad4`, `quad8`, `quad9`). |
| `zig build demo03-texturing -Doptimize=ReleaseFast` | `python -m feebee.pydemos.demo03_texturing` | Speckle texturing and B-spline sampler demo. |
| `zig build demo04-materials -Doptimize=ReleaseFast` | `python -m feebee.pydemos.demo04_materials` | Materials and shading demo. |
| `zig build demo05-nested-refraction -Doptimize=ReleaseFast` | `python -m feebee.pydemos.demo05_nested_refraction` | Nested refractive volumes demo. |
| `zig build demo06-dynamic-deformation -Doptimize=ReleaseFast` | `python -m feebee.pydemos.demo06_dynamic_deformation` | Multi-frame dynamic deformation demo. |
| `zig build demo07-dof-stereo -Doptimize=ReleaseFast` | `python -m feebee.pydemos.demo07_dof_stereo` | Stereo and thin-lens depth-of-field demo. |
| `zig build demo08-ray-cast` | `python -m feebee.pydemos.demo08_ray_cast` | Triangle ray casting. |

Compile all demos without running them:

```shell
zig build demos-check
```

## Verification and regression tests

The Zig test suites are separated by purpose and runtime. Builds default to
`f64` with SIMD enabled; see `zig build --help` for precision and SIMD options.

| Command | Purpose |
| --- | --- |
| `zig build test-unit` | Fast native unit and smoke tests. |
| `zig build test-basic` | Ray-casting regressions against Feebee's own basic renders. |
| `zig build test-fast -Doptimize=ReleaseSafe` | Fast C++ Feebee parity benchmark suite. |
| `zig build test-full -Doptimize=ReleaseSafe` | Full-resolution C++ Feebee parity suite. |
| `zig build test` | Run all registered test suites. |

The basic suite uses Riley's scene inputs. For a fresh checkout, copy Riley's
`data/edge/` inputs and `texture/speck128_*` inputs to the matching Feebee
paths. The FIMG references in `gold/basic_feebee/` capture
Feebee's current ray-casting results. Feebee currently uses a single-root
solver. To generate a fresh candidate set, choose a new output directory.

```shell
zig build -j1 gen-gold-basic -Dprecision=f64 -Dsimd=on -- gold/basic_feebee_new
```

The generator writes an FIMG and a TIFF preview for each reference. Track the
FIMG files in `gold/basic_feebee/`. TIFF previews are local.

Run the Python parity suite after installing the bindings.

```shell
python -m pytest
```

Pytest builds and runs the Zig demos first, then compares each Python output
image byte-for-byte against its Zig counterpart. It caches the Zig renders by
the toolchain, build options, source, and fixture hashes. Set
`FEEBEE_FORCE_ZIG_RENDER=1` to refresh the cache. After changing native code,
rerun the editable install to rebuild the Python extension. Regenerate the
C header and Cython declarations with `lagobind gen` after changing the C ABI.

## Zig API

The main Zig library entry point is [src/feebee/zig/feebee.zig](./src/feebee/zig/feebee.zig).
External applications can add Feebee as a Zig package dependency, attach its
`feebee` module to their own module, and use `@import("feebee")`. Feebee
exposes entry points and types directly, for example `feebee.render`,
`feebee.CameraInput`, and `feebee.MeshInput`.

## Project Layout

Useful locations:

- `src/`: Zig demos, tests, benchmarks, and the core Feebee source
- `src/feebee/zig/`: core Zig ray-tracing pipeline implementation
- `src/feebee/zig/feebee.zig`: main Zig module entry point
- `src/feebee/python/`: Python public API
- `src/feebee/cython/`: Cython bridge and generated ABI declarations
- `src/feebee/pydemos/`: Python demos
- `src/feebee/pytests/`: Python tests and Zig demo parity
- `gold/`: Feebee basic regression renders and C++ Feebee parity references
- `data/`: scene, mesh, and texture inputs
- `out/`: Zig render and benchmark output
- `scripts/`: helper and analysis scripts
- `zigdev.sh`: local development wrapper forwarding `--fork` to `../lagomath` and `../luca-render`

## Contributors

- Lloyd Fletcher ([ScepticalRabbit](https://github.com/ScepticalRabbit)), UK Atomic Energy Authority
- Joel Hirst ([JoelPhys](https://github.com/JoelPhys)), UK Atomic Energy Authority
- Wiera Bielajewa ([WieraB](https://github.com/WieraB)), UK Atomic Energy Authority
- James Panayis ([james-panayis](https://github.com/james-panayis)), UK Atomic Energy Authority
- Megan Sampson ([meganasampson](https://github.com/meganasampson)), UK Atomic Energy Authority

## Dedication

Named for Feebee, and in memory of Riley, her sister and bondmate.

[luca]: https://github.com/Computer-Aided-Validation-Laboratory/luca-render
[lagomath]: https://github.com/Computer-Aided-Validation-Laboratory/lagomath
[lagobind]: https://github.com/Computer-Aided-Validation-Laboratory/lagobind
