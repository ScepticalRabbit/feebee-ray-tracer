<p align="center"><strong>A native Zig ray tracer for scientific camera simulation and digital image correlation.</strong></p>

<p align="center">
  <a href="https://ziglang.org/download/"><img src="https://img.shields.io/badge/Zig-0.17.1-F7A41D?logo=zig&logoColor=white" alt="Zig version"></a>
  <a href="https://github.com/Computer-Aided-Validation-Laboratory/feebee-ray-tracer/actions/workflows/zig-tests.yaml"><img src="https://img.shields.io/github/actions/workflow/status/Computer-Aided-Validation-Laboratory/feebee-ray-tracer/zig-tests.yaml?branch=main&label=zig-tests" alt="Zig Tests"></a>
  <a href="https://github.com/Computer-Aided-Validation-Laboratory/feebee-ray-tracer/blob/main/LICENSE"><img src="https://img.shields.io/github/license/Computer-Aided-Validation-Laboratory/feebee-ray-tracer" alt="MIT license"></a>
</p>

Feebee is an experimental open-source ray tracer written in Zig for scientific camera simulation and digital image correlation (DIC). It is a native Zig translation and performance-oriented redesign of the C++ Feebee ray tracer in `pyvale`, supporting higher-order finite element surfaces (`tri3`, `tri6`, `quad4`, `quad8`, and `quad9`), physically based materials and nested refraction, speckle texturing with B-spline interpolation, multi-frame deformation, and stereo/thin-lens camera models.

Feebee's Zig core uses `comptime` specialisation, SIMD with `@Vector`, and multi-threaded BVH construction and rendering to keep the ray-tracing pipeline fast and explicit.

## Quick start: Zig

Feebee uses [Zig 0.17.1](https://ziglang.org/download/). Clone the repository,
then run the smallest demo from the repository root:

```shell
zig build demo00-quickstart
```

Zig fetches [Luca][luca] and its pinned [Lagomath][lagomath] dependency
automatically. Builds default to `f64` with SIMD enabled. Add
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

## User Demos

Run the Zig commands from the repository root. Renders are written under `out/`.
Browse all demos in [src/](./src/).

| Command | Description |
| --- | --- |
| `zig build demo00-quickstart` | Basic triangle quickstart demo. |
| `zig build demo01-basic-scene -Doptimize=ReleaseFast` | Plate-with-hole scene demo. |
| `zig build demo02-element-types -Doptimize=ReleaseFast` | All five supported element types (`tri3`, `tri6`, `quad4`, `quad8`, `quad9`). |
| `zig build demo03-texturing -Doptimize=ReleaseFast` | Speckle texturing and B-spline sampler demo. |
| `zig build demo04-materials -Doptimize=ReleaseFast` | Materials and shading demo. |
| `zig build demo05-nested-refraction -Doptimize=ReleaseFast` | Nested refractive volumes demo. |
| `zig build demo06-dynamic-deformation -Doptimize=ReleaseFast` | Multi-frame dynamic deformation demo. |
| `zig build demo07-dof-stereo -Doptimize=ReleaseFast` | Stereo and thin-lens depth-of-field demo. |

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
| `zig build test-fast -Doptimize=ReleaseSafe` | Fast C++ Feebee parity benchmark suite. |
| `zig build test-full -Doptimize=ReleaseSafe` | Full-resolution C++ Feebee parity suite. |
| `zig build test` | Run all registered test suites. |

## Zig API

The main Zig library entry point is [src/feebee/zig/feebee.zig](./src/feebee/zig/feebee.zig).
External applications can add Feebee as a Zig package dependency, attach its
`feebee` module to their own module, and use `@import("feebee")`. Feebee
depends on [Luca][luca] and accesses [Lagomath][lagomath] through Luca.

## Project Layout

Useful locations:

- `src/`: Zig demos, tests, benchmarks, and the core Feebee source
- `src/feebee/zig/`: core Zig ray-tracing pipeline implementation
- `src/feebee/zig/feebee.zig`: main Zig module entry point
- `gold/`: gold reference renders for C++ Feebee parity testing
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
