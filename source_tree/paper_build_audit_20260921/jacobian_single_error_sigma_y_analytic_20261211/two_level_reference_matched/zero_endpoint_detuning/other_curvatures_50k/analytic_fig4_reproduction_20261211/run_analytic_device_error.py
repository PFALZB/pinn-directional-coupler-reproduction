"""Run one analytic-sensitivity Fig. 4 curvature optimization."""

import argparse
import os
from pathlib import Path
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

HERE = Path(__file__).resolve().parent
OLD_CURVATURE = HERE.parent
ZERO_ENDPOINT = OLD_CURVATURE.parent
MATCHED = ZERO_ENDPOINT.parent
CLONE = MATCHED.parent
sys.path[:0] = [str(OLD_CURVATURE), str(ZERO_ENDPOINT), str(MATCHED), str(CLONE)]

import train_curvature as analytic_curvature

AXES = ("spacing", "contrast", "length", "wavelength", "birobust", "birobust-area-matched")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("axis", choices=AXES)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    limit = 20000 if args.axis == "birobust" else 50000
    steps = args.steps if args.steps is not None else (1 if args.smoke else limit)
    if not 1 <= steps <= limit:
        parser.error(f"--steps must be between 1 and {limit}")
    output_root = args.output_root.resolve()
    if args.axis.startswith("birobust"):
        reference = "delta" if args.axis == "birobust-area-matched" else "omega"
        ports = analytic_curvature.ports
        ports.INTEGRAL_DESIGNS = {args.axis: (reference, 5e4, 1e4)}
        ports.run(args.axis, args.cpu, steps, args.smoke, output_root=output_root)
        return

    response = analytic_curvature.matched.d.device_response
    response.RUN_DIRECTORY = str(output_root)
    if args.axis == "wavelength":
        # The zero-port wrapper normally writes beside its own source. Route
        # wavelength outputs into the same isolated reproduction folder as
        # the other three axes.
        analytic_curvature.ports.HERE = OLD_CURVATURE
        analytic_curvature.curvature.WEIGHT = 2.88e8
        analytic_curvature.ports.run("wavelength", args.cpu, steps, args.smoke)
    else:
        analytic_curvature.curvature.WEIGHT = 1.44e9
        analytic_curvature.run(args.axis, args.cpu, steps, args.smoke)


if __name__ == "__main__":
    main()
