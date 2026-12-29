"""Run the Zig demos first, then compare all Python demo images against them."""

import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pytest

_SOURCE_ROOT = Path(__file__).resolve().parents[3]
ROOT = _SOURCE_ROOT if (_SOURCE_ROOT / "data" / "fast").is_dir() else Path.cwd()
DATA = ROOT / "data" / "fast"
BUILD_OPTIONS = ("-Doptimize=ReleaseFast", "-Dprecision=f64", "-Dsimd=on")
DEMOS = (
    "demo00_quickstart",
    "demo01_basic_scene",
    "demo02_element_types",
    "demo03_texturing",
    "demo04_materials",
    "demo05_nested_refraction",
    "demo06_dynamic_deformation",
    "demo07_dof_stereo",
    "demo08_ray_cast",
)


def _select_zig_runner():
    zig = shutil.which("zig")
    if zig is not None:
        return [zig]
    try:
        import ziglang  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Zig not found on PATH and 'ziglang' is not installed."
        ) from exc
    return [sys.executable, "-m", "ziglang"]


def _probe_zig_version(runner):
    return subprocess.check_output(
        [*runner, "version"],
        text=True,
    ).strip()


def _expected_images(name):
    demo = importlib.import_module(f"feebee.pydemos.{name}")
    if not hasattr(demo, "SCENE"):
        return {"rtimage_0_cam0.bmp"}
    scene = json.loads((DATA / demo.SCENE / "scene.json").read_text())
    extension = "tiff" if name == "demo06_dynamic_deformation" else "bmp"
    return {
        f"rtimage_{frame}_cam{camera}.{extension}"
        for frame in range(scene["frame_count"])
        for camera in range(len(scene["cameras"]))
    }


def _images(directory):
    if not directory.is_dir():
        return set()
    return {
        path.name for path in directory.iterdir()
        if path.is_file() and path.suffix in (".bmp", ".tiff") and path.stat().st_size
    }


def _zig_sources_sha(command, version, forks):
    digest = hashlib.sha256(json.dumps([command, version]).encode())
    paths = [ROOT / name for name in ("build.zig", "build.zig.zon")]
    paths.extend((ROOT / "src").rglob("*.zig"))
    paths.extend(path for path in (ROOT / "vendor").rglob("*") if path.is_file())
    paths.extend(path for path in DATA.rglob("*") if path.is_file())
    for dependency in {ROOT.parent / "luca-render", *forks}:
        paths.extend(dependency.glob("build.zig*"))
        paths.extend((dependency / "src").rglob("*.zig"))
    for path in sorted(paths):
        digest.update(os.path.relpath(path, ROOT).encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


@pytest.fixture(scope="session")
def ensure_zig_demo_renders(pytestconfig):
    runner = _select_zig_runner()
    targets = [name.replace("_", "-") for name in DEMOS]
    forks = [
        (ROOT / path).resolve()
        for path in os.getenv("FEEBEE_ZIG_FORKS", "").split(os.pathsep)
        if path
    ]
    command = [
        *runner, "build", *targets, *BUILD_OPTIONS,
        *(f"--fork={path}" for path in forks),
    ]
    signature = _zig_sources_sha(
        command,
        _probe_zig_version(runner),
        forks,
    )
    expected = {demo: _expected_images(demo) for demo in DEMOS}
    cached = pytestconfig.cache.get("feebee/zig_demos", {})
    cache_dir = pytestconfig.cache.mkdir("feebee_zig_demos")
    if cached.get("sha256") == signature and os.getenv("FEEBEE_FORCE_ZIG_RENDER") != "1":
        output = cache_dir / cached["directory"] / "out"
        if all(_images(output / name) == files for name, files in expected.items()):
            print("Reusing cached Zig demo renders.")
            return output

    work_dir = Path(tempfile.mkdtemp(prefix="render-", dir=cache_dir))
    try:
        try:
            (work_dir / "data").symlink_to(ROOT / "data", target_is_directory=True)
        except OSError:
            shutil.copytree(DATA, work_dir / "data" / "fast")
        subprocess.run([*command, f"-Ddemo-work-dir={work_dir}"], cwd=ROOT, check=True)
        output = work_dir / "out"
        for name, files in expected.items():
            assert _images(output / name) == files, f"Incomplete Zig output for {name}"
    except BaseException:
        shutil.rmtree(work_dir)
        raise
    pytestconfig.cache.set(
        "feebee/zig_demos", {"sha256": signature, "directory": work_dir.name}
    )
    return output


@pytest.mark.parametrize("name", DEMOS)
def test_demo_parity(name, ensure_zig_demo_renders, tmp_path):
    demo = importlib.import_module(f"feebee.pydemos.{name}")
    python_output = tmp_path / name
    if hasattr(demo, "SCENE"):
        demo.run(python_output, DATA)
    else:
        demo.run(python_output)
    zig_output = ensure_zig_demo_renders / name
    images = _images(zig_output)
    assert _images(python_output) == images
    for image in sorted(images):
        assert (python_output / image).read_bytes() == (zig_output / image).read_bytes(), image


def test_native_camera_error(tmp_path):
    from feebee import Camera, render_triangles
    from feebee.pydemos.demo00_quickstart import COLORS, VERTICES

    with pytest.raises(RuntimeError, match="InvalidDimensions"):
        render_triangles(VERTICES, COLORS, tmp_path, camera=Camera(resolution=(0, 10)))
