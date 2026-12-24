"""Extract Sobol direction numbers from C++ Feebee into a binary table."""

from pathlib import Path
import re
import struct


SOBOL_CPP = (
    Path.home()
    / "pyvale"
    / "src"
    / "pyvale"
    / "feebee"
    / "cpp"
    / "sobol"
    / "sobol.cpp"
)
OUT_BIN = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "feebee"
    / "zig"
    / "sobol_matrices.bin"
)


def main() -> None:
    text = SOBOL_CPP.read_text(encoding="utf-8")
    start = text.index("Matrices::matrices[")
    brace_open = text.index("{", start)
    brace_close = text.index("};", brace_open)
    body = text[brace_open + 1 : brace_close]

    tokens = re.findall(r"0x[0-9a-fA-F]+", body)
    expected = 1024 * 52
    if len(tokens) != expected:
        raise ValueError(
            f"Expected {expected} Sobol entries, found {len(tokens)}."
        )

    values = [int(tok, 16) for tok in tokens]
    OUT_BIN.parent.mkdir(parents=True, exist_ok=True)
    with OUT_BIN.open("wb") as fh:
        fh.write(struct.pack(f"<{expected}Q", *values))
    print(f"Wrote {len(values)} u64 entries ({OUT_BIN.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
