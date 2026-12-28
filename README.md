<h1 align="center">Feebee</h1>

<p align="center"><strong>A high performance ray tracer for scientific camera simulation and digital image correlation.</strong></p>

<p align="center">
  <a href="https://ziglang.org/download/"><img src="https://img.shields.io/badge/Zig-0.17.1-F7A41D?logo=zig&logoColor=white" alt="Zig version"></a>
  <a href="https://github.com/Computer-Aided-Validation-Laboratory/feebee-ray-tracer/actions/workflows/zig-tests.yaml"><img src="https://img.shields.io/github/actions/workflow/status/Computer-Aided-Validation-Laboratory/feebee-ray-tracer/zig-tests.yaml?branch=main&label=zig-tests" alt="Zig Tests"></a>
  <a href="https://github.com/Computer-Aided-Validation-Laboratory/feebee-ray-tracer/actions/workflows/python-package.yaml"><img src="https://img.shields.io/github/actions/workflow/status/Computer-Aided-Validation-Laboratory/feebee-ray-tracer/python-package.yaml?branch=main&label=python-tests" alt="Python Tests"></a>
  <a href="https://github.com/Computer-Aided-Validation-Laboratory/feebee-ray-tracer/blob/main/LICENSE"><img src="https://img.shields.io/github/license/Computer-Aided-Validation-Laboratory/feebee-ray-tracer" alt="MIT license"></a>
</p>

Feebee is an open-source ray tracer written in Zig for scientific camera simulation and digital image correlation (DIC). It supports higher-order finite element surfaces (`tri3`, `tri6`, `quad4`, `quad8`, and `quad9`), physically based materials and nested refraction, speckle texturing with B-spline interpolation, multi-frame deformation, and stereo/thin-lens camera models.

Feebee's Zig core uses `comptime` specialisation, SIMD with `@Vector`, and multi-threaded BVH construction and rendering to keep the ray-tracing pipeline fast and direct. It is available as a Zig library and executable, a C-compatible ABI, and Python bindings backed by the compiled Zig library.

## Quick start: Zig

Feebee uses [Zig 0.17.1](https://ziglang.org/download/). Clone the repository, then run the smallest demo from the repository root:

```shell
zig build demo00-quickstart
```

Zig fetches [Luca][luca] and its pinned [Lagomath][lagomath] dependency automatically. Builds default to `f64` with SIMD enabled. Add `-Doptimize=ReleaseFast` for faster rendering, or see `zig build --help` for more options.

Renders are written to `out/`.

## Quick start: Python

The Python package requires Python 3.11 or later, a C compiler, and Zig 0.17.1. Install from the repository root:

```shell
python -m pip install -e .
python -m feebee.pydemos.demo00_quickstart
```

Python renders are written to `out_python/`. Python demos accept `--output-dir`, and scene-based demos also accept `--data-dir`.

Use `feebee.render_triangles` for NumPy-compatible triangle meshes and `feebee.render_scene` for exported scene directories such as those in `data/fast`.

## Examples

Run the commands from the repository root. Zig writes to `out/` and Python writes to `out_python/`.

Browse the complete [Zig demos](./src/) or [Python demos](./src/feebee/pydemos/).

### Quickstart triangles

A minimal scene rendering coloured triangles.

```shell
zig build demo00-quickstart
python -m feebee.pydemos.demo00_quickstart
```

<p align="center">
  <img src="./images/demo00_quickstart.png" alt="Quickstart triangles demo" width="320">
</p>

### Element types and texturing

Render all five supported element types (`tri3`, `tri6`, `quad4`, `quad8`, `quad9`) and speckle texturing with B-spline sampling.

```shell
zig build demo02-element-types -Doptimize=ReleaseFast
python -m feebee.pydemos.demo02_element_types

zig build demo03-texturing -Doptimize=ReleaseFast
python -m feebee.pydemos.demo03_texturing
```

| Element Types | Speckle Texturing |
| :---: | :---: |
| <img src="./images/demo02_element_types.png" alt="All five element types demo" width="320"> | <img src="./images/demo03_texturing.png" alt="Speckle texturing demo" width="320"> |

### Materials and nested refraction

Physically based materials and nested refractive volumes.

```shell
zig build demo04-materials -Doptimize=ReleaseFast
python -m feebee.pydemos.demo04_materials

zig build demo05-nested-refraction -Doptimize=ReleaseFast
python -m feebee.pydemos.demo05_nested_refraction
```

| Materials | Nested Refraction |
| :---: | :---: |
| <img src="./images/demo04_materials.png" alt="Materials and shading demo" width="320"> | <img src="./images/demo05_nested_refraction.png" alt="Nested refraction demo" width="320"> |

### Stereo and thin-lens depth of field

A stereo camera pair with thin-lens depth of field.

```shell
zig build demo07-dof-stereo -Doptimize=ReleaseFast
python -m feebee.pydemos.demo07_dof_stereo
```

| Camera 0 | Camera 1 |
| :---: | :---: |
| <img src="./images/demo07_dof_stereo_cam0.png" alt="Stereo DOF Camera 0" width="320"> | <img src="./images/demo07_dof_stereo_cam1.png" alt="Stereo DOF Camera 1" width="320"> |

### All demos

| Zig | Python | Scene |
| --- | --- | --- |
| `zig build demo00-quickstart` | `python -m feebee.pydemos.demo00_quickstart` | Basic triangle quickstart demo. |
| `zig build demo01-basic-scene -Doptimize=ReleaseFast` | `python -m feebee.pydemos.demo01_basic_scene` | Plate-with-hole scene demo. |
| `zig build demo02-element-types -Doptimize=ReleaseFast` | `python -m feebee.pydemos.demo02_element_types` | All five element types (`tri3`, `tri6`, `quad4`, `quad8`, `quad9`). |
| `zig build demo03-texturing -Doptimize=ReleaseFast` | `python -m feebee.pydemos.demo03_texturing` | Speckle texturing and B-spline sampler demo. |
| `zig build demo04-materials -Doptimize=ReleaseFast` | `python -m feebee.pydemos.demo04_materials` | Materials and shading demo. |
| `zig build demo05-nested-refraction -Doptimize=ReleaseFast` | `python -m feebee.pydemos.demo05_nested_refraction` | Nested refractive volumes demo. |
| `zig build demo06-dynamic-deformation -Doptimize=ReleaseFast` | `python -m feebee.pydemos.demo06_dynamic_deformation` | Multi-frame dynamic deformation demo. |
| `zig build demo07-dof-stereo -Doptimize=ReleaseFast` | `python -m feebee.pydemos.demo07_dof_stereo` | Stereo and thin-lens depth-of-field demo. |
| `zig build demo08-ray-cast` | `python -m feebee.pydemos.demo08_ray_cast` | Triangle ray casting. |

## Developer Documentation

For developer installation, editable Zig forks with `luca-render` and `lagomath`, and running the full test suites, see [dev/README.md](./dev/README.md).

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
