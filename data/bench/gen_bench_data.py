#!/usr/bin/env python3
"""On-demand generator for Riley-style geometry benchmark meshes.

Ported from ~/riley-raster/data/bench/gen_bench_data.py (MIT License) with
zero external dependencies beyond NumPy. Generated CSV directories under
data/bench/ are git-ignored so large meshes are never committed.

Examples:
    .venv/bin/python data/bench/gen_bench_data.py --sizes 1e5
    .venv/bin/python data/bench/gen_bench_data.py --sizes 1e4,1e5 --elements tri3,quad4
    .venv/bin/python data/bench/gen_bench_data.py --all
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


ALL_ELEMENTS = ("tri3", "quad4", "tri6", "quad8", "quad9")
WIDTH = 16.0
HEIGHT = 10.0
SPHERE_CENTER = np.array((0.0, 0.0, 5.0), dtype=np.float64)
SPHERE_ORIENT_TOL = 1.0e-12

SIZE_TARGETS = {
    "1e2": 100,
    "1e3": 1_000,
    "1e4": 10_000,
    "1e5": 100_000,
    "1e6": 1_000_000,
}


def save_csv(path: Path, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = "%.10f" if np.issubdtype(data.dtype, np.floating) else "%d"
    np.savetxt(path, data, delimiter=",", fmt=fmt)


def compute_uvs(
    coords: np.ndarray,
    u_range: tuple[float, float] = (0.4, 0.6),
    v_range: tuple[float, float] = (0.4, 0.6),
) -> np.ndarray:
    xmin, ymin, _ = np.min(coords, axis=0)
    xmax, ymax, _ = np.max(coords, axis=0)
    xrng = max(float(xmax - xmin), 1.0)
    yrng = max(float(ymax - ymin), 1.0)
    uvs = np.zeros((len(coords), 2), dtype=np.float64)
    u_span = u_range[1] - u_range[0]
    v_span = v_range[1] - v_range[0]
    uvs[:, 0] = u_range[0] + u_span * (coords[:, 0] - xmin) / xrng
    uvs[:, 1] = v_range[0] + v_span * (coords[:, 1] - ymin) / yrng
    return uvs


def compute_rgb_fields(coords: np.ndarray) -> np.ndarray:
    xmin, ymin, _ = np.min(coords, axis=0)
    xmax, ymax, _ = np.max(coords, axis=0)
    xrng = max(float(xmax - xmin), 1.0)
    yrng = max(float(ymax - ymin), 1.0)
    xn = (coords[:, 0] - xmin) / xrng
    yn = (coords[:, 1] - ymin) / yrng
    red = xn
    green = yn
    blue = 1.0 - 0.5 * (xn + yn)
    return np.column_stack([red, green, blue])


def generate_grid(
    etype: str,
    out_dir: Path,
    grid_n: int = 320,
    write_fields: bool = False,
) -> tuple[int, int]:
    """Vectorised grid mesh generator matching Riley's exact node ordering."""
    is_higher = etype in ("tri6", "quad8", "quad9")
    step = 2 if is_higher else 1
    xn = grid_n * step
    yn = grid_n * step
    cols = xn + 1

    x_vals = np.linspace(0.0, WIDTH, xn + 1)
    y_vals = np.linspace(0.0, HEIGHT, yn + 1)
    xv, yv = np.meshgrid(x_vals, y_vals)
    coords = np.column_stack(
        [xv.ravel(), yv.ravel(), np.zeros(xv.size, dtype=np.float64)]
    )

    jj = np.arange(0, yn, step, dtype=np.int64)[:, None]
    ii = np.arange(0, xn, step, dtype=np.int64)[None, :]
    i0 = (jj * cols + ii).ravel()
    i1 = i0 + step
    i3 = i0 + step * cols
    i2 = i3 + step

    if etype == "tri3":
        t0 = np.stack([i0, i1, i2], axis=1)
        t1 = np.stack([i0, i2, i3], axis=1)
        conn = np.empty((2 * i0.size, 3), dtype=np.int64)
        conn[0::2] = t0
        conn[1::2] = t1
    elif etype == "quad4":
        conn = np.stack([i0, i1, i2, i3], axis=1)
    elif etype == "tri6":
        m01 = i0 + 1
        m12 = i1 + cols
        m23 = i3 + 1
        m30 = i0 + cols
        m02 = i0 + cols + 1
        t0 = np.stack([i0, i1, i2, m01, m12, m02], axis=1)
        t1 = np.stack([i0, i2, i3, m02, m23, m30], axis=1)
        conn = np.empty((2 * i0.size, 6), dtype=np.int64)
        conn[0::2] = t0
        conn[1::2] = t1
    elif etype == "quad8":
        m01 = i0 + 1
        m12 = i1 + cols
        m23 = i3 + 1
        m30 = i0 + cols
        conn = np.stack([i0, i1, i2, i3, m01, m12, m23, m30], axis=1)
    elif etype == "quad9":
        m01 = i0 + 1
        m12 = i1 + cols
        m23 = i3 + 1
        m30 = i0 + cols
        mc = i0 + cols + 1
        conn = np.stack([i0, i1, i2, i3, m01, m12, m23, m30, mc], axis=1)
    else:
        raise ValueError(f"Unsupported element type: {etype}")

    save_csv(out_dir / "coords.csv", coords)
    save_csv(out_dir / "connect.csv", conn)
    if write_fields:
        save_csv(out_dir / "field.csv", compute_rgb_fields(coords))
        save_csv(out_dir / "uvs.csv", compute_uvs(coords))
    return len(coords), len(conn)


def generate_fullscreen(
    etype: str,
    out_dir: Path,
    write_fields: bool = False,
) -> tuple[int, int]:
    """Generate a single-quad / two-triangle fullscreen mesh (from Riley)."""
    if etype in ("tri6", "quad8", "quad9"):
        coords = np.array(
            [
                [0.0, 0.0, 0.0],
                [WIDTH, 0.0, 0.0],
                [WIDTH, HEIGHT, 0.0],
                [0.0, HEIGHT, 0.0],
                [WIDTH * 0.5, 0.0, 0.0],
                [WIDTH, HEIGHT * 0.5, 0.0],
                [WIDTH * 0.5, HEIGHT, 0.0],
                [0.0, HEIGHT * 0.5, 0.0],
                [WIDTH * 0.5, HEIGHT * 0.5, 0.0],
            ],
            dtype=np.float64,
        )
        if etype == "tri6":
            conn = np.array([[0, 1, 2, 4, 5, 8], [0, 2, 3, 8, 6, 7]])
        elif etype == "quad8":
            conn = np.array([[0, 1, 2, 3, 4, 5, 6, 7]])
        else:
            conn = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8]])
    else:
        coords = np.array(
            [[0.0, 0.0, 0.0], [WIDTH, 0.0, 0.0], [WIDTH, HEIGHT, 0.0], [0.0, HEIGHT, 0.0]],
            dtype=np.float64,
        )
        if etype == "tri3":
            conn = np.array([[0, 1, 2], [0, 2, 3]])
        else:
            conn = np.array([[0, 1, 2, 3]])

    save_csv(out_dir / "coords.csv", coords)
    save_csv(out_dir / "connect.csv", conn)
    if write_fields:
        save_csv(out_dir / "field.csv", compute_rgb_fields(coords))
        save_csv(out_dir / "uvs.csv", compute_uvs(coords))
    return len(coords), len(conn)


def generate_sphere(
    etype: str,
    out_dir: Path,
    n_target: int,
    write_fields: bool = False,
) -> tuple[int, int]:
    """Generate a UV sphere mesh matching Riley's outward-facing winding."""
    side = int(np.sqrt(n_target)) + 1
    is_high = etype in ("tri6", "quad8", "quad9")
    grid_side = side * 2 if is_high else side
    rows = grid_side + 1
    cols = grid_side + 1

    v_vals = np.linspace(0.0, np.pi, rows)
    u_vals = np.linspace(-np.pi, np.pi, cols)
    uu_grid, vv_grid = np.meshgrid(u_vals, v_vals)
    coords = np.column_stack(
        [
            (np.cos(uu_grid) * np.sin(vv_grid)).ravel(),
            (np.sin(uu_grid) * np.sin(vv_grid)).ravel(),
            (np.cos(vv_grid) + 5.0).ravel(),
        ]
    )

    step = 2 if is_high else 1
    conn: list[list[int]] = []
    for rr in range(0, grid_side, step):
        for cc in range(0, grid_side, step):
            i0 = rr * cols + cc
            i1 = rr * cols + (cc + step)
            i2 = (rr + step) * cols + (cc + step)
            i3 = (rr + step) * cols + cc
            if etype == "tri3":
                conn.append([i0, i3, i2])
                conn.append([i0, i2, i1])
            elif etype == "quad4":
                conn.append([i0, i3, i2, i1])
            elif etype == "tri6":
                m01 = (rr + 1) * cols + cc
                m12 = (rr + 2) * cols + (cc + 1)
                m20 = (rr + 1) * cols + (cc + 1)
                conn.append([i0, i3, i2, m01, m12, m20])
                m01_b = (rr + 1) * cols + (cc + 1)
                m12_b = (rr + 1) * cols + (cc + 2)
                m20_b = rr * cols + (cc + 1)
                conn.append([i0, i2, i1, m01_b, m12_b, m20_b])
            elif etype in ("quad8", "quad9"):
                m01 = rr * cols + (cc + 1)
                m12 = (rr + 1) * cols + (cc + 2)
                m23 = (rr + 2) * cols + (cc + 1)
                m30 = (rr + 1) * cols + cc
                quad = [i0, i3, i2, i1, m30, m23, m12, m01]
                if etype == "quad9":
                    quad.append((rr + 1) * cols + (cc + 1))
                conn.append(quad)

    conn_arr = np.asarray(conn, dtype=np.int64)
    save_csv(out_dir / "coords.csv", coords)
    save_csv(out_dir / "connect.csv", conn_arr)
    if write_fields:
        u_norm = 0.4 + 0.2 * ((uu_grid.ravel() + np.pi) / (2.0 * np.pi))
        v_norm = 0.4 + 0.2 * (vv_grid.ravel() / np.pi)
        uvs = np.column_stack([u_norm, v_norm])
        fields = np.column_stack(
            [u_norm, v_norm, 1.0 - 0.5 * (u_norm + v_norm)]
        )
        save_csv(out_dir / "uvs.csv", uvs)
        save_csv(out_dir / "field.csv", fields)
    return len(coords), len(conn_arr)


def grid_n_for_target(etype: str, target_elems: int) -> int:
    if "tri" in etype:
        return max(1, int(round(np.sqrt(target_elems / 2.0))))
    return max(1, int(round(np.sqrt(float(target_elems)))))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate Riley-style geometry benchmark meshes on demand."
    )
    parser.add_argument(
        "--elements",
        default=",".join(ALL_ELEMENTS),
        help="Comma-separated element types (default: tri3,quad4,tri6,quad8,quad9)",
    )
    parser.add_argument(
        "--sizes",
        default="1e5",
        help=(
            "Comma-separated presets: fullraster,geom,1e2,1e3,1e4,1e5,1e6,"
            "sphere200,sphere2000,sphere20000 (default: 1e5)"
        ),
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Generate all Riley presets (fullraster,geom,1e2..1e5,spheres)",
    )
    parser.add_argument(
        "--out-root",
        default="data/bench",
        help="Output root directory (default: data/bench)",
    )
    parser.add_argument(
        "--write-fields",
        action="store_true",
        help="Also write field.csv and uvs.csv",
    )
    args = parser.parse_args()

    out_root = Path(args.out_root)
    elements = [e.strip() for e in args.elements.split(",") if e.strip()]
    if args.all:
        sizes = [
            "fullraster",
            "geom",
            "1e2",
            "1e3",
            "1e4",
            "1e5",
            "sphere200",
            "sphere2000",
            "sphere20000",
        ]
    else:
        sizes = [s.strip() for s in args.sizes.split(",") if s.strip()]

    for etype in elements:
        for size_tag in sizes:
            if size_tag == "fullraster":
                out_dir = out_root / f"{etype}_fullraster"
                n_nodes, n_elems = generate_fullscreen(
                    etype,
                    out_dir,
                    write_fields=args.write_fields,
                )
            elif size_tag == "geom":
                out_dir = out_root / f"{etype}_geom"
                n_nodes, n_elems = generate_grid(
                    etype,
                    out_dir,
                    grid_n=320,
                    write_fields=args.write_fields,
                )
            elif size_tag in SIZE_TARGETS:
                grid_n = grid_n_for_target(etype, SIZE_TARGETS[size_tag])
                out_dir = out_root / f"{etype}_geom_{size_tag}"
                n_nodes, n_elems = generate_grid(
                    etype,
                    out_dir,
                    grid_n=grid_n,
                    write_fields=args.write_fields,
                )
            elif size_tag == "sphere200":
                out_dir = out_root / f"{etype}_sphere200"
                n_nodes, n_elems = generate_sphere(
                    etype,
                    out_dir,
                    n_target=200,
                    write_fields=args.write_fields,
                )
            elif size_tag == "sphere2000":
                out_dir = out_root / f"{etype}_sphere2000"
                n_nodes, n_elems = generate_sphere(
                    etype,
                    out_dir,
                    n_target=2000,
                    write_fields=args.write_fields,
                )
            elif size_tag == "sphere20000":
                out_dir = out_root / f"{etype}_sphere20000"
                n_nodes, n_elems = generate_sphere(
                    etype,
                    out_dir,
                    n_target=20000,
                    write_fields=args.write_fields,
                )
            else:
                raise ValueError(f"Unknown size tag: {size_tag}")

            print(
                f"Generated {out_dir}: {n_elems} elems, {n_nodes} nodes"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
