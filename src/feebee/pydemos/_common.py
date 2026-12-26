import argparse
from pathlib import Path


def main(render, name, *, needs_data=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("out_python") / name)
    if needs_data:
        parser.add_argument("--data-dir", type=Path, default=Path("data/fast"))
    args = parser.parse_args()
    if needs_data:
        render(args.output_dir, args.data_dir)
    else:
        render(args.output_dir)
