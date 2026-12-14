"""Reference budgets and differentiable geometry for the four continuations."""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent
CHECKPOINT = AUDIT / "geometry_consistent_birobust_20261204/run"
REFERENCE_DIR = AUDIT / "apl_geometry_revision_20261204/geometry_holdout/controls"
sys.dont_write_bytecode = True
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["MPLCONFIGDIR"] = str(HERE / "mpl")
sys.path[:0] = [
    str(HERE),
    str(CHECKPOINT.parent),
    str(AUDIT / "apl_geometry_revision_20261204/bpm"),
]

import numpy as np
import torch
import torch.nn.functional as F
import geometry_dynamics as gd
import analytic_geometry as analytic
import check_matched_ports as ports
import analytic_device_response as device_response

MU = 1e-6
SLOPE_LIMIT = 0.15
FLOORS = {"omega": 2.492, "delta": 3.044}  # nominal edge gaps in micrometres
AXES = {"spacing": "omega", "contrast": "omega", "length": "omega", "wavelength": "delta"}
CONTRAST = analytic.NCORE - analytic.NCLAD
WAVELENGTH_UM = 2*np.pi / analytic.K0
CONTROL_KEYS = ("theta", "beta", "omega", "delta")
GEOMETRY_KEYS = ("gap", "half_width", "gap_prime", "half_width_prime")
NOMINAL_LAYER = gd.Waveguide().layer


def grid(count):
    return (torch.arange(count, dtype=torch.float64)+.5)/count


@lru_cache(maxsize=3)
def source(which):
    path = (CHECKPOINT / "controls.npz" if which == "seed" else
            REFERENCE_DIR / f"tseng_2014_{which}_coupler.npz")
    return ports.Profile(ports.cd.protocol(path, which), 0.0, 0.0)


def archived_geometry(which, t):
    values = source(which).sample(t.detach().numpy().reshape(-1), "smoothed")
    return tuple(torch.as_tensor(values[k]/MU) for k in GEOMETRY_KEYS)


@contextmanager
def material(contrast_shift, wavelength_shift):
    saved = analytic.K0, analytic.NCORE, analytic.NA2
    try:
        if torch.is_tensor(wavelength_shift):
            analytic.K0 = wavelength_shift.new_tensor(2*np.pi)/(WAVELENGTH_UM+wavelength_shift)
        else:
            analytic.K0 = 2*np.pi/(WAVELENGTH_UM+wavelength_shift)
        analytic.NCORE += contrast_shift
        analytic.NA2 = analytic.NCORE**2-analytic.NCLAD**2
        yield
    finally:
        analytic.K0, analytic.NCORE, analytic.NA2 = saved


def project(geo, t, axis=None, bias=0.0):
    """Bias units are 100 nm, 1% contrast, 1% length, and 10 nm, respectively."""
    D, h, dp, hp = geo
    if axis == "spacing":
        D = D + .1*bias
    dn = .01*CONTRAST*bias if axis == "contrast" else 0.0
    dl = .01*bias if axis == "wavelength" else 0.0
    with material(dn, dl):
        x = NOMINAL_LAYER.from_geometry(D*MU, h*MU, dp*MU, hp*MU, t)
    if axis == "length":
        stretch = 1+.01*bias
        return torch.stack((stretch*x["kx"], x["ky"], stretch*x["Delta"]), -1)
    return torch.stack((x["kx"], x["ky"], x["Delta"]), -1)


def jacobian(geo, coordinate, nominal, axis, eps=.01):
    """Finite-difference reference for verification and archived callers."""
    if axis == "length":
        return nominal*torch.as_tensor([.01, 0., .01])
    return (project(geo, coordinate, axis, eps)-project(geo, coordinate, axis, -eps))/(2*eps)


def project_derivatives(geo, coordinate, nominal, axis):
    """First and second derivatives from explicit coefficients at zero bias."""
    _, first, second = device_response.projection_series(geo, coordinate, nominal, axis)
    return first, second


def propagate(v, dt, direction=None):
    """Preserve the two-mode norm and optionally differentiate the slice product."""
    x, y, d = v.unbind(-1)
    real_identity = torch.eye(2, dtype=v.dtype, device=v.device)
    radius2 = x*x+y*y+d*d
    radius = torch.sqrt(radius2+1e-30)
    tau = dt/2
    cosine = torch.cos(tau*radius)
    f = tau*torch.sinc(tau*radius/np.pi)
    k = torch.complex(x,y)
    m = torch.stack((d,k,k.conj(),-d),-1).unflatten(-1,(2,2))
    u = cosine[:,None,None]*real_identity-1j*f[:,None,None]*m
    if direction is not None:
        dx,dy,dd = direction.unbind(-1)
        dk = torch.complex(dx,dy)
        dm = torch.stack((dd,dk,dk.conj(),-dd),-1).unflatten(-1,(2,2))
        along = (v*direction).sum(-1)
        cosine_derivative = -tau*f*along
        near = tau*radius < .001
        safe_radius2 = torch.where(near,torch.ones_like(radius2),radius2)
        df = torch.where(near,-tau**3/3+tau**5*radius2/30,
                         (tau*cosine-f)/safe_radius2)*along
        du = (cosine_derivative[:,None,None]*real_identity
              -1j*(df[:,None,None]*m+f[:,None,None]*dm))
    while len(u)>1:
        end = len(u)//2*2
        right,left = u[1:end:2],u[:end:2]
        if direction is not None:
            updates = du[1:end:2]@left+right@du[:end:2]
            du = torch.cat((updates,du[end:]),0)
        u = torch.cat((right@left,u[end:]),0)
    state = u[0,:,1]
    return state if direction is None else (state,du[0,:,1])


def transverse_response(state, tangent):
    # This determinant removes the component parallel to the normalized state.
    return (state[0]*tangent[1]-state[1]*tangent[0]).abs().square()


def port_mask(t):
    q = ((t-.1)/.8).clamp(0,1)
    parabola = 4*q*(1-q)
    return parabola**3, 15*parabola**2*(1-2*q)


def make_model():
    return gd.core.PINN(output_dim=4, hidden_layers=5, neurons=120)


class Device:
    def __init__(self, budget, config, area_points=1536):
        self.budget = budget
        self.config = config
        self.floor = gd.MEAN_WIDTH/MU+FLOORS[budget]
        self.reference_points = 12800
        t = grid(self.reference_points)
        ge = archived_geometry(budget,t)
        self.target_area = float(analytic.project(ge[0],ge[1],connection=False)[0].mean())
        self.area_coordinate = grid(area_points).view(-1,1)*config.T
        self.robust_coordinate = grid(512).view(-1,1)*config.T
        self.reference_net = make_model().double()
        self.reference_net.load_state_dict(torch.load(CHECKPOINT/"model.pt",weights_only=True))
        self.reference_net.requires_grad_(False)
        self.area_seed = self.seed(self.area_coordinate, False)
        self.robust_seed = self.seed(self.robust_coordinate, True)
        self.last_shift = 0.

    def fields(self,net,s):
        return gd.nominal.build(net,s,self.config)

    def seed(self,s,derivatives):
        coordinate = s.detach().clone().requires_grad_(derivatives)
        t = coordinate.flatten()/self.config.T
        mean = archived_geometry("seed",t)
        mask, mp = port_mask(t.detach())
        if derivatives:
            a = self.fields(self.reference_net,coordinate)
            log_k = a["omega"].clamp_min(1e-15).log().flatten()
            det = a["delta"].flatten()
            log_prime = gd.derivative(log_k,coordinate,scale=1/self.config.T).flatten()
            det_prime = gd.derivative(det,coordinate,scale=1/self.config.T).flatten()
            original = tuple(v.detach() for v in (log_k,det,log_prime,det_prime))
        else:
            with torch.no_grad():
                a = self.fields(self.reference_net,coordinate)
                original = (a["omega"].flatten().clamp_min(1e-15).log(),a["delta"].flatten())
        return mean,mask,mp,original

    def shape(self, a, s, seed, derivatives):
        mean,mask,mp,original = seed
        log_k = a["omega"].flatten().clamp_min(1e-15).log()
        det = a["delta"].flatten()
        inv_decay_um = 1/(gd.DECAY*MU)
        width_scale_um = self.config.tf/(2*gd.LENGTH*gd.WIDTH_G*MU)
        dx = -(log_k-original[0])*inv_decay_um
        dh = (det-original[1])*width_scale_um
        D,h,dp,hp = mean
        raw = D-self.floor+mask*dx
        if not derivatives:
            return raw,h+mask*dh,mask
        log_prime = gd.derivative(log_k,s,scale=1/self.config.T).flatten()
        det_prime = gd.derivative(det,s,scale=1/self.config.T).flatten()
        dxp = -(log_prime-original[2])*inv_decay_um
        dhp = (det_prime-original[3])*width_scale_um
        return raw,h+mask*dh,mask,dp+mask*dxp+mp*dx,hp+mask*dhp+mp*dh,mp

    def geometry(self, shape, shift):
        d,h,m,*rates = shape
        positive = (d+m*shift)/.10
        D = self.floor+.10*F.softplus(positive)
        if not rates:
            return D,h
        dp,hp,mp = rates
        return D,h,torch.sigmoid(positive)*(dp+mp*shift),hp

    def area_shift(self, a):
        shape = self.shape(a,self.area_coordinate,self.area_seed,False)

        def residual(shift):
            D,h = self.geometry(shape,shift)
            return analytic.project(D,h,connection=False)[0].mean()-self.target_area

        with torch.no_grad():
            shift = float(self.last_shift)
            for _ in range(24):
                value = float(residual(shift))
                slope = float((residual(shift+.001)-residual(shift-.001))/.002)
                if not slope < -1e-6:
                    raise ValueError(f"{self.budget}: nondecreasing area at {shift:g}")
                if abs(value)<1e-11:
                    break
                shift -= min(1.5,max(-1.5,value/slope))
            if abs(float(residual(shift)))>1e-8:
                raise ValueError(f"{self.budget}: projected-area normalization failed")
        self.last_shift = shift
        return shift-residual(shift)/slope

    def sample(self,net,t):
        area = self.fields(net,self.area_coordinate)
        shift = self.area_shift(area).detach()
        chunks = []
        for coordinate in t.split(1600):
            s = (coordinate.view(-1,1)*self.config.T).detach().requires_grad_()
            a = self.fields(net,s)
            shape = self.shape(a,s,self.seed(s,True),True)
            chunks.append(tuple(v.detach() for v in self.geometry(shape,shift)))
        return tuple(torch.cat(values) for values in zip(*chunks))
