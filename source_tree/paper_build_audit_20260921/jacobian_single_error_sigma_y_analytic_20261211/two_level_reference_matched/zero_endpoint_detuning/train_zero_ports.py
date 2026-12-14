"""Run the matched-area PINN with exactly equal widths at both waveguide ports."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
MATCHED = HERE.parent
CURVATURE = MATCHED / "wavelength_curvature_50k"

sys.path[:0] = [str(MATCHED), str(CURVATURE)]
import train_matched as matched
import train_wavelength as curvature
import torch

gd = matched.gd
d = matched.d
OriginalWaveguide = matched.MatchedWaveguide
original_config = matched.stock.config
static_verify = matched.verify
WINDOW = 1 / (2 * gd.TABLE_POINTS)
INTEGRAL_DESIGNS = {"delta": ("delta", 5e4, 0.), "omega": ("omega", 0., 1e4),
                    "birobust": ("omega", 5e4, 1e4)}


class ZeroEndpointWaveguide(OriginalWaveguide):
    @staticmethod
    def raw_geometry(omega, delta, xi):
        distance, half_width, mask = OriginalWaveguide.raw_geometry(omega, delta, xi)
        end_distance = torch.minimum(xi, 1 - xi)
        u = (end_distance / WINDOW).clamp(0., 1.)
        # Restrict the change to the original clamped interval. The fifth-order
        # vanishing gives zero terminal width and connection slopes.
        port_gate = u.pow(5) * (21 - 35 * u + 15 * u.square())
        return distance, half_width * port_gate, mask * port_gate


def config():
    return replace(original_config(), delta_endpoint=0.)


def verify_zero(net, waveguide, cfg, output=None, points=12800):
    checked = static_verify(net, waveguide, cfg, output=output, points=points)
    xi = torch.tensor([0., 1.])
    coords = (xi[:, None] * cfg.T).requires_grad_()
    fields = gd.nominal.build(net, coords, cfg)
    beta_prime = gd.derivative(fields["beta"], coords, scale=fields["scale"]).detach().flatten()
    torch.testing.assert_close(fields["delta"].detach().flatten(), torch.zeros_like(xi), rtol=0, atol=1e-12)
    torch.testing.assert_close(fields["beta"].detach().flatten(), xi.new_full((2,), -math.pi / 2), rtol=0, atol=1e-12)
    torch.testing.assert_close(beta_prime, torch.zeros_like(xi), rtol=0, atol=1e-12)
    geometry, projected, _ = matched.export_fields(net, waveguide, cfg, xi)
    torch.testing.assert_close(geometry[:, 1] / d.MU, torch.zeros_like(xi), rtol=0, atol=1e-10)
    torch.testing.assert_close(projected[:, 2], torch.zeros_like(xi), rtol=0, atol=1e-10)
    torch.testing.assert_close(projected[:, 1], torch.zeros_like(xi), rtol=0, atol=1e-10)
    checked["ports"] = dict(beta_endpoint=fields["beta"].detach().flatten().tolist(),
                            beta_endpoint_slope=beta_prime.tolist(),
                            projected_detuning_endpoint=projected[:, 2].tolist(),
                            projected_omega_x_endpoint=projected[:, 0].tolist(),
                            projected_omega_y_endpoint=projected[:, 1].tolist(),
                            widths_um=[[(gd.MEAN_WIDTH + float(h)) / d.MU, (gd.MEAN_WIDTH - float(h)) / d.MU]
                                       for h in geometry[:, 1]])
    return checked


def run(design, cpu, steps, smoke, output_root=None):
    directory = d.device_response.RUN_DIRECTORY if design == "wavelength" else "analytic_autodiff"
    run_root = HERE / directory if output_root is None else Path(output_root)
    matched.HERE = run_root
    matched.MatchedWaveguide = ZeroEndpointWaveguide
    matched.stock.config = config
    output = run_root / ("smoke" if smoke else "runs") / design
    output.mkdir(parents=True, exist_ok=True)
    provenance = dict(design=design, steps=steps, cpu=cpu, delta_endpoint=0., taper_width_xi=WINDOW,
                      source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    manifest = output / "endpoint_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != provenance:
        raise ValueError("Zero-detuning endpoint settings differ from the existing checkpoint")
    matched.stock.json_write(manifest, provenance)
    if design == "wavelength":
        curvature.HERE = HERE
        curvature.verify_static = verify_zero
        curvature.main(cpu, steps, smoke)
    else:
        matched.DESIGNS = INTEGRAL_DESIGNS
        matched.verify = verify_zero
        curvature.pilot.atomic_replace.install()
        matched.run(design, cpu, steps, smoke)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", choices=(*INTEGRAL_DESIGNS, "wavelength"), required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    limit = 50000 if args.design == "wavelength" else 20000
    steps = limit if args.steps is None else args.steps
    if not 1 <= steps <= limit:
        parser.error(f"--steps must be between 1 and {limit}")
    run(args.design, args.cpu, steps, args.smoke)
