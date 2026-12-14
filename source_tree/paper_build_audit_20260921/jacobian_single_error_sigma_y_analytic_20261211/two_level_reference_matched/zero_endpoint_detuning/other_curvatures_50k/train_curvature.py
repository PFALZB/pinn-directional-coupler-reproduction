"""Train a single device-error curvature at the Omega area with zero port detuning."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import train_zero_ports as ports

matched = ports.matched
curvature = ports.curvature
pilot = curvature.pilot
BIAS_UNITS = {
    "spacing": "100 nm center-to-center spacing offset",
    "contrast": "1% relative core-cladding index contrast change",
    "length": "1% relative device length change",
}


def run(axis, cpu, steps, smoke):
    method = matched.d.device_response
    run_root = HERE / method.RUN_DIRECTORY
    output = run_root / ("smoke" if smoke else "runs") / axis
    sources = (
        Path(__file__),
        Path(ports.__file__),
        Path(curvature.__file__),
        Path(matched.__file__),
        Path(matched.d.__file__),
        Path(pilot.__file__),
        Path(pilot.direct.__file__),
        curvature.PILOT_DIR / "residual_integrals.py",
        curvature.PILOT_DIR.parent / "second_order/response.py",
        Path(matched.d.gd.__file__),
        Path(matched.d.analytic.__file__),
        Path(matched.d.analytic.reference.__file__),
        Path(method.__file__),
    )
    manifest = {
        "axis": axis,
        "bias_unit": BIAS_UNITS[axis],
        "reference": "omega",
        "delta_endpoint": 0.0,
        "taper_width_xi": ports.WINDOW,
        "loss": "dynamics + standard regularization + weight * F''(0)^2",
        "weight": curvature.WEIGHT,
        "lambda_first": 0.0,
        "device_derivative_method": method.METHOD,
        "finite_difference_validation_step": pilot.original.FD_STEP,
        "steps": steps,
        "cpu": cpu,
        "hashes": {str(path): sha256(path.read_bytes()).hexdigest() for path in sources},
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "curvature_manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError(f"{axis} run already exists with different inputs")
    matched.stock.json_write(path, manifest)

    # Each invocation uses one fresh process and one physical bias direction.
    # Reuse the wavelength objective and dense verification in the same frame.
    pilot.AXIS = axis
    curvature.verify_static = ports.verify_zero
    matched.HERE = run_root
    matched.MatchedWaveguide = ports.ZeroEndpointWaveguide
    matched.stock.config = ports.config
    matched.DESIGNS = {axis: ("omega", 0.0, 0.0)}
    matched.verify = curvature.verify
    matched.gd.objective = curvature.objective
    pilot.atomic_replace.install()
    matched.run(axis, cpu, steps, smoke)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--axis", choices=BIAS_UNITS, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.steps <= 50000:
        parser.error("--steps must be between 1 and 50000")
    run(args.axis, args.cpu, args.steps, args.smoke)
