"""Differentiable local geometry -> projected K and moving-basis B.

Coordinates are xi=z/L. All public geometry lengths and their xi derivatives
are SI metres; angular controls are dimensionless. The local real basis is
the analytic isolated TE0 pair, symmetrically orthogonalized, with the same
CONSTANT right-column sign flip as the previous matched-model audit.

forward(omega_real, delta_map, omega_real_prime, delta_map_prime, xi) uses the
original empirical maps only to DEFINE geometry, then evaluates the actual
projected operator from a validated C2 tensor-cubic interpolation table.
Returned kx=2L K_LR, Delta=L(K_RR-K_LL), ky=2L B_LR. In the paper's swapped
psi=(A_R,A_L) representation the Hamiltonian y component is -ky.

B is linear in geometry velocities: B_LR = bc*c_z + bD*D_z + bw*dw_z,
where c is guide mean centre, D separation and dw=(wL-wR)/2. No independent
imaginary coupling is introduced. The phase must agree with these outputs.

The table is valid only for the nominal wavelength/index material settings.
Physical-error BPM validation must recompute its material-dependent modes.
Out-of-domain queries are flagged and, by default, rejected. Non-strict mode
clamps lookup coordinates and returns valid=False; this is NOT extrapolation
and cannot be accepted as a physical candidate.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
sys.dont_write_bytecode = True

import numpy as np
from scipy.interpolate import CubicSpline
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
ROOT = EXPERIMENT.parents[1]
VALIDATION = EXPERIMENT / "validation"
DEFAULT_TABLE = VALIDATION / "geometry_table_v2.npz"
OLD_SOURCE = ROOT / "paper_build_audit_20260921/derivative_coupling_20261029/run_audit.py"
FEATURES = ("kx", "Delta", "bc_per_um", "bD_per_um", "bw_per_um")
LENGTH = 2e-3
MEAN_WIDTH = 2e-6
REFERENCE_D = 2e-6
REFERENCE_KAPPA = 21478.0
DECAY = 0.578e6
WIDTH_G = 1.4372e10
OFFSET = 0.8289


def _old():
    name = "phase_geometry_reference"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, OLD_SOURCE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def exact_coefficients(D_um: float, dw_um: float, quad: int = 64):
    """Independent local analytic projection; no interpolation or FD masks."""
    old = _old()
    D, dw = D_um * 1e-6, dw_um * 1e-6
    g = dict(D=D, xl=-D/2, xr=D/2, wl=MEAN_WIDTH+dw, wr=MEAN_WIDTH-dw,
             xlp=0., xrp=0., wlp=0., wrp=0.)
    x, w = old.quadrature(g, quad)
    left = old.profile(x, g["xl"], g["wl"])
    right = old.profile(x, g["xr"], g["wr"])
    phi = np.column_stack((left[0], right[0]))
    grad = np.column_stack((left[1], right[1]))
    S = phi.T @ (w[:, None] * phi)
    T = old.matrix_roots(S)[0]
    mask = ((abs(x-g["xl"]) <= g["wl"]/2) |
            (abs(x-g["xr"]) <= g["wr"]/2))
    n2 = np.where(mask, old.BASE.core_index**2, old.BASE.cladding_index**2)
    k0 = 2*np.pi/old.BASE.wavelength
    M = (grad.T @ (w[:, None]*grad) - k0*k0 *
         (phi.T @ ((w*(n2-old.BASE.reference_index**2))[:, None]*phi)))
    M /= 2*k0*old.BASE.reference_index
    K = old.R @ T @ M @ T @ old.R
    factor = -0.5/np.sqrt(1-S[0, 1]**2)
    derivatives = (
        np.column_stack((-left[1], -right[1])),
        np.column_stack((0.5*left[1], -0.5*right[1])),
        np.column_stack((left[2], -right[2])),
    )
    connection = []
    for dp in derivatives:
        C = phi.T @ (w[:, None]*dp)
        connection.append(factor*(C[0, 1]-C[1, 0])*1e-6)
    return np.asarray([2*LENGTH*K[0, 1], LENGTH*(K[1, 1]-K[0, 0]), *connection])


def build_table(path=DEFAULT_TABLE, d_step_um=.05, dw_step_um=.01, quad=64):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refuse to overwrite table {path}")
    started = time.perf_counter()
    d_axis = np.linspace(3.8, 28., round((28.-3.8)/d_step_um)+1)
    w_axis = np.linspace(-.6, .6, round(1.2/dw_step_um)+1)
    values = np.empty((len(d_axis), len(w_axis), len(FEATURES)))
    for i, d in enumerate(d_axis):
        for j, dw in enumerate(w_axis):
            values[i, j] = exact_coefficients(float(d), float(dw), quad)
        if i % 40 == 0:
            print(f"geometry table {i+1}/{len(d_axis)} rows", flush=True)
    # CubicSpline coefficients are descending powers. Unit cell coordinates
    # keep the polynomial conditioning independent of SI length scales.
    cx = CubicSpline(np.arange(len(d_axis)), values, axis=0).c
    cy = CubicSpline(np.arange(len(w_axis)), cx, axis=2).c
    # cy[y_power,y_cell,x_power,x_cell,feature] -> cell,feature,x_power,y_power.
    coeff = cy.transpose(3, 1, 4, 2, 0)
    old = _old()
    metadata = dict(features=FEATURES, d_um=[float(d_axis[0]), float(d_axis[-1])],
        dw_um=[float(w_axis[0]), float(w_axis[-1])], shape=list(values.shape),
        length_m=LENGTH, mean_width_m=MEAN_WIDTH, quad=quad,
        d_step_um=float(d_axis[1]-d_axis[0]), dw_step_um=float(w_axis[1]-w_axis[0]),
        elapsed_seconds=time.perf_counter()-started,
        wavelength_m=old.BASE.wavelength, core_index=old.BASE.core_index,
        cladding_index=old.BASE.cladding_index, reference_index=old.BASE.reference_index,
        reference_source=str(OLD_SOURCE), reference_sha256=hashlib.sha256(OLD_SOURCE.read_bytes()).hexdigest(),
        builder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        basis="real symmetric orthogonalization, constant right sign -1",
        interpolation="C2 tensor-product not-a-knot cubic spline, clamped invalid queries")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, d_axis=d_axis, dw_axis=w_axis, values=values,
                        coefficients=coeff, metadata=np.asarray(json.dumps(metadata)))
    path.with_suffix('.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return metadata


class GeometryLayer(nn.Module):
    def __init__(self, table_path=DEFAULT_TABLE, strict=True):
        super().__init__()
        self.strict = bool(strict)
        with np.load(table_path) as data:
            self.metadata = json.loads(str(data['metadata']))
            self.register_buffer('d_axis_um', torch.from_numpy(data['d_axis'].copy()))
            self.register_buffer('dw_axis_um', torch.from_numpy(data['dw_axis'].copy()))
            self.register_buffer('coefficients', torch.from_numpy(data['coefficients'].copy()))

    def lookup(self, D_m, dw_m, *, strict=None, derivatives=False):
        D_m, dw_m = torch.broadcast_tensors(D_m, dw_m)
        x, y = D_m*1e6, dw_m*1e6
        valid = (torch.isfinite(x) & torch.isfinite(y) &
                 (x >= self.d_axis_um[0]) & (x <= self.d_axis_um[-1]) &
                 (y >= self.dw_axis_um[0]) & (y <= self.dw_axis_um[-1]))
        if (self.strict if strict is None else strict) and not bool(valid.all().detach()):
            raise ValueError("Geometry query outside calibrated D/dw bounds; do not extrapolate")
        xc = x.clamp(self.d_axis_um[0], self.d_axis_um[-1])
        yc = y.clamp(self.dw_axis_um[0], self.dw_axis_um[-1])
        xp = (xc-self.d_axis_um[0])/(self.d_axis_um[1]-self.d_axis_um[0])
        yp = (yc-self.dw_axis_um[0])/(self.dw_axis_um[1]-self.dw_axis_um[0])
        ix = xp.floor().to(torch.long).clamp(0, len(self.d_axis_um)-2)
        iy = yp.floor().to(torch.long).clamp(0, len(self.dw_axis_um)-2)
        tx, ty = xp-ix, yp-iy
        c = self.coefficients[ix, iy]
        # Horner evaluation keeps first and second geometry derivatives in AD.
        cy = ((c[..., 0]*ty[..., None, None]+c[..., 1])*ty[..., None, None]+c[..., 2])*ty[..., None, None]+c[..., 3]
        result = ((cy[..., 0]*tx[..., None]+cy[..., 1])*tx[..., None]+cy[..., 2])*tx[..., None]+cy[..., 3]
        if derivatives:
            dx = ((3*cy[..., 0]*tx[..., None]+2*cy[..., 1])*tx[..., None]+cy[..., 2])
            dx = dx*1e6/(self.d_axis_um[1]-self.d_axis_um[0])
            dyc = (3*c[..., 0]*ty[..., None, None]+2*c[..., 1])*ty[..., None, None]+c[..., 2]
            dy = ((dyc[..., 0]*tx[..., None]+dyc[..., 1])*tx[..., None]+dyc[..., 2])*tx[..., None]+dyc[..., 3]
            dy = dy*1e6/(self.dw_axis_um[1]-self.dw_axis_um[0])
            return result, valid, dx, dy
        return result, valid

    def inverse_static(self, omega_real, Delta, iterations=4, *, strict=None):
        """Invert actual projected (2L KLR, L[KRR-KLL]) at nominal material.

        Initial empirical geometry followed by differentiable Newton updates.
        The returned residual must be checked by caller; four iterations are
        expected to suffice only in the calibrated neighbourhood. Coordinates
        and all Newton Jacobians remain in the PyTorch computational graph.
        """
        use_strict = self.strict if strict is None else strict
        positive = torch.isfinite(omega_real) & (omega_real > 0)
        if use_strict and not bool(positive.all().detach()):
            raise ValueError("Static inverse requires positive real coupling")
        safe = omega_real.clamp_min(torch.finfo(omega_real.dtype).tiny)
        D = REFERENCE_D-torch.log(safe/(2*LENGTH*REFERENCE_KAPPA))/DECAY
        dw = (Delta/(2*LENGTH)+OFFSET)/WIDTH_G
        all_valid = positive
        for _ in range(iterations):
            value, valid, jD, jw = self.lookup(D, dw, strict=use_strict, derivatives=True)
            all_valid = all_valid & valid
            r0, r1 = value[..., 0]-omega_real, value[..., 1]-Delta
            determinant = jD[..., 0]*jw[..., 1]-jw[..., 0]*jD[..., 1]
            step_D = (jw[..., 1]*r0-jw[..., 0]*r1)/determinant
            step_w = (-jD[..., 1]*r0+jD[..., 0]*r1)/determinant
            D, dw = D-step_D, dw-step_w
        value, valid = self.lookup(D, dw, strict=use_strict)
        residual = torch.stack((value[..., 0]-omega_real, value[..., 1]-Delta), dim=-1)
        return dict(D_m=D, dw_m=dw, kx=value[..., 0], Delta=value[..., 1],
                    residual=residual, valid=all_valid & valid)

    def from_geometry(self, D_m, dw_m, D_prime_m, dw_prime_m, xi,
                      *, center_prime_m=None, strict=None):
        values, valid = self.lookup(D_m, dw_m, strict=strict)
        if center_prime_m is None:
            center_prime_m = torch.where(xi < .5, .5*D_prime_m, -.5*D_prime_m)
        # Coefficients are /um, geometry derivatives converted m/xi -> um/xi.
        b_xi = (values[..., 2]*center_prime_m + values[..., 3]*D_prime_m +
                values[..., 4]*dw_prime_m)*1e6
        return dict(kx=values[..., 0], Delta=values[..., 1], ky=2*b_xi,
                    D_m=D_m, dw_m=dw_m, D_prime_m=D_prime_m,
                    dw_prime_m=dw_prime_m, center_prime_m=center_prime_m, valid=valid)

    def forward(self, omega_real, delta_map, omega_real_prime, delta_map_prime,
                xi, *, center_prime_m=None, strict=None):
        positive = torch.isfinite(omega_real) & (omega_real > 0)
        use_strict = self.strict if strict is None else strict
        if use_strict and not bool(positive.all().detach()):
            raise ValueError("Empirical log-spacing map requires omega_real > 0")
        # The clamp prevents NaN in a non-strict rejected sample. It must never
        # be interpreted as a valid continuation of the logarithmic mapping.
        safe_omega = omega_real.clamp_min(torch.finfo(omega_real.dtype).tiny)
        D = REFERENCE_D-torch.log(safe_omega/(2*LENGTH*REFERENCE_KAPPA))/DECAY
        dw = (delta_map/(2*LENGTH)+OFFSET)/WIDTH_G
        Dp = -omega_real_prime/(DECAY*safe_omega)
        dwp = delta_map_prime/(2*LENGTH*WIDTH_G)
        result = self.from_geometry(D, dw, Dp, dwp, xi,
            center_prime_m=center_prime_m, strict=use_strict)
        result['valid'] = result['valid'] & positive
        return result


def validate(path=DEFAULT_TABLE, samples=200, seed=20261103):
    started = time.perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rng = np.random.default_rng(seed)
    layer = GeometryLayer(path)
    points = np.column_stack((rng.uniform(3.81, 27.99, samples), rng.uniform(-.599, .599, samples)))
    x = torch.tensor(points[:, 0]*1e-6, dtype=torch.float64, requires_grad=True)
    y = torch.tensor(points[:, 1]*1e-6, dtype=torch.float64, requires_grad=True)
    actual, valid = layer.lookup(x, y)
    reference = np.asarray([exact_coefficients(*p, quad=96) for p in points])
    errors = actual.detach().numpy()-reference
    max_errors = np.max(abs(errors), axis=0)
    # Validate autograd geometry derivatives against direct projection finite
    # differences at independent points, using SI geometry derivatives.
    deriv_errors = []
    for axis, inp in enumerate((x, y)):
        for feature in range(5):
            ad = torch.autograd.grad(actual[:, feature].sum(), inp, retain_graph=True)[0].detach().numpy()*1e-6
            h = 2e-5
            fd=[]
            for p in points[:24]:
                plus=p.copy(); minus=p.copy(); plus[axis]+=h; minus[axis]-=h
                fd.append((exact_coefficients(*plus, quad=96)[feature]-exact_coefficients(*minus, quad=96)[feature])/(2*h))
            fd=np.asarray(fd)
            deriv_errors.append(dict(axis=axis, feature=FEATURES[feature],
                max_absolute_error_per_um=float(np.max(abs(ad[:24]-fd))),
                relative_l2=float(np.linalg.norm(ad[:24]-fd)/max(np.linalg.norm(fd),1e-12))))
    # Compare whole existing trajectories independently with the original
    # projection, including xi derivatives and original guide centre rule.
    old = _old()
    trajectories=[]
    for name in old.RUNS:
        geom=old.Geometry(name)
        xis=(np.arange(800)+.5)/800
        gs=[geom.at(float(xi*LENGTH)) for xi in xis]
        tensor=lambda a: torch.tensor(a,dtype=torch.float64)
        query=layer.from_geometry(tensor([g['D'] for g in gs]),
            tensor([(g['wl']-g['wr'])/2 for g in gs]),
            tensor([(g['xrp']-g['xlp'])*LENGTH for g in gs]),
            tensor([g['wlp']*LENGTH for g in gs]),tensor(xis),
            center_prime_m=tensor([(g['xrp']+g['xlp'])*LENGTH/2 for g in gs]))
        independent=[old.local(g,96)[0] for g in gs]
        target=np.array([[2*LENGTH*r['kproj'],2*LENGTH*r['deltaproj'],2*LENGTH*r['d']] for r in independent])
        estimated=np.column_stack([query[k].detach().numpy() for k in ('kx','Delta','ky')])
        deltaH=.5*np.linalg.norm(estimated-target,axis=1)
        # Operator Duhamel bound on any pure-state probability difference:
        # |p_est-p_ref| <= 2 integral ||H_est-H_ref|| dxi (both Hermitian).
        bound=float(2*np.mean(deltaH))
        psi_exact=np.array([1.+0j,0.+0j]); psi_lookup=psi_exact.copy()
        for source, state_name in ((target,'exact'),(estimated,'lookup')):
            state=np.array([1.+0j,0.+0j])
            for k,de,d in source:
                state=old.traceless_step(k/2,de/2,d/2,1/800)@state
            if state_name=='exact': psi_exact=state
            else: psi_lookup=state
        trajectories.append(dict(case=name,max_kx_Delta_ky_error=np.max(abs(estimated-target),axis=0).tolist(),
            conservative_probability_error_bound=bound,
            efficiency_exact=float(abs(psi_exact[1])**2),efficiency_lookup=float(abs(psi_lookup[1])**2),
            efficiency_difference=float(abs(psi_exact[1])**2-abs(psi_lookup[1])**2)))
    # Explicit invalid queries and a second-order derivative graph check.
    _, invalid=layer.lookup(torch.tensor([3e-6]),torch.tensor([0.]),strict=False)
    assert not bool(invalid[0])
    grad=torch.autograd.grad(actual[:,0].sum(), x, create_graph=True)[0]
    second=torch.autograd.grad(grad.sum(),x)[0]
    assert torch.isfinite(second).all()
    passed=(bool(valid.all()) and max_errors[0]<2e-5 and max_errors[1]<2e-5 and
            all(abs(t['efficiency_difference'])<1e-7 for t in trajectories))
    report=dict(status='passed' if passed else 'failed',seed=seed,heldout_samples=samples,
        table=str(Path(path).resolve()),table_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        reference_quad=96,maximum_absolute_errors=dict(zip(FEATURES,map(float,max_errors))),
        derivative_checks=deriv_errors,old_trajectory_checks=trajectories,
        invalid_query_flag_passed=True,second_derivative_finite=True,
        intended_probability_accuracy=1e-7,elapsed_seconds=time.perf_counter()-started,
        scope='Nominal material parameters, calibrated geometry domain only. Full FD/BPM comparison remains independent.')
    VALIDATION.mkdir(exist_ok=True)
    (VALIDATION/(Path(path).stem+'_validation.json')).write_text(json.dumps(report,indent=2),encoding='utf-8')
    np.savez_compressed(VALIDATION/(Path(path).stem+'_heldout.npz'),points_um=points,reference=reference,
                        interpolated=actual.detach().numpy())
    print(json.dumps(report,indent=2),flush=True)
    if not passed:
        raise RuntimeError('Geometry lookup validation did not meet intended accuracy')
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--build',action='store_true')
    parser.add_argument('--validate',action='store_true')
    parser.add_argument('--table',type=Path,default=DEFAULT_TABLE)
    parser.add_argument('--d-step-um',type=float,default=.05)
    parser.add_argument('--dw-step-um',type=float,default=.01)
    args=parser.parse_args()
    if args.build:
        print(json.dumps(build_table(args.table,args.d_step_um,args.dw_step_um),indent=2),flush=True)
    if args.validate:
        validate(args.table)
