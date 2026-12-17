"""Optimize one geometry against four analytic device-error curvatures."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MATCHED = ROOT / "two_level_reference_matched"
ZERO = MATCHED / "zero_endpoint_detuning"
CURVATURE = MATCHED / "wavelength_curvature_50k"
sys.path[:0] = [str(ZERO), str(CURVATURE), str(MATCHED)]

import train_wavelength as base
import train_zero_ports as ports
import torch

matched = base.matched
pilot = base.pilot
WEIGHTS = {"spacing": 360000000.0, "contrast": 360000000.0, "length": 720000000.0, "wavelength": 72000000.0}
AREA_OVER_PI = 2.166
original_response = pilot.response


def joint_objective(net, waveguide, collocation, cfg, form):
    """Evaluate the nominal losses once and add four independent curvature penalties."""
    responses = {}

    def collect_responses(*args):
        previous_axis = pilot.AXIS
        try:
            for axis in WEIGHTS:
                pilot.AXIS = axis
                responses[axis] = original_response(*args)
        finally:
            pilot.AXIS = previous_axis
        return responses["spacing"]

    pilot.response = collect_responses
    try:
        losses = base.objective(net, waveguide, collocation, cfg, form)
    finally:
        pilot.response = original_response
    penalty = sum(WEIGHTS[axis] * values[2].square() for axis, values in responses.items())
    losses["total"] = losses["total"] + penalty
    losses["robustness"] = penalty
    for axis, (_, slope, curvature) in responses.items():
        losses[f"{axis}_first"] = slope
        losses[f"{axis}_second"] = curvature
    return losses


def verify_joint(net, waveguide, cfg, output=None, points=12800):
    """Compare each analytic response with direct propagation on the same geometry."""
    previous_axis = pilot.AXIS
    results = {}
    try:
        for index, axis in enumerate(WEIGHTS):
            pilot.AXIS = axis
            result = base.verify(net, waveguide, cfg, output=output if index == 0 else None, points=points)
            results[axis] = result
    finally:
        pilot.AXIS = previous_axis
    return {"area_over_pi": results["spacing"]["area_over_pi"],
            "closed_target": results["spacing"]["closed_target"], "axes": results}


def main(cpu, steps, smoke):
    global HERE
    HERE = args.output_root.resolve()
    HERE.mkdir(parents=True, exist_ok=True)
    metadata = {
        "area_over_pi": AREA_OVER_PI,
        "curvature_weights": WEIGHTS,
        "loss": "nominal dynamics + regularization + sum(weight * F_second^2)",
        "bias_units": {"spacing": "100 nm", "contrast": "1% relative", "length": "1% relative",
                       "wavelength": "10 nm"},
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    metadata_path = HERE / "joint_objective.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text(encoding="utf-8")) != metadata:
        raise ValueError("Joint objective metadata differs from the existing run")
    matched.stock.json_write(metadata_path, metadata)
    base.WEIGHT = 0.
    matched.HERE = HERE
    matched.reference_area = lambda _reference: AREA_OVER_PI * math.pi
    matched.MatchedWaveguide = ports.ZeroEndpointWaveguide
    matched.stock.config = ports.config
    base.verify_static = ports.verify_zero
    matched.verify = verify_joint
    matched.gd.objective = joint_objective
    matched.DESIGNS["joint"] = ("omega", 0., 0.)
    pilot.atomic_replace.install()
    matched.run("joint", cpu, steps, smoke)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.steps <= 50000:
        parser.error("--steps must be between 1 and 50000")
    main(args.cpu, args.steps, args.smoke)
