"""Verify the selected and reference layouts with the same scalar field solver."""
from dataclasses import replace
import csv
import json
import os

import numpy as np
from scipy.interpolate import CubicHermiteSpline
import device as d

BPM_AXES = {
    "spacing":"spacing_offset_um",
    "contrast":"core_cladding_contrast_change_percent",
    "length":"longitudinal_scale",
    "wavelength":"wavelength_um",
}


def observe(axis,parameter,geometry,dx_nm,steps):
    baseline = d.ports.BASE
    solver = d.ports.SOLVER
    cfg,spacing,length_ratio = solver.perturbation_configuration(baseline,BPM_AXES[axis],parameter)
    cfg = replace(cfg,device_length=baseline.device_length*length_ratio,
                  transverse_step=dx_nm*1e-9,transverse_window=80e-6,
                  points_per_interval=steps//400)
    t = np.linspace(0,1,steps+1)
    gap,h = geometry(t)
    gap = gap+spacing
    if gap.min()<=cfg.nominal_width or abs(h).max()>=cfg.nominal_width:
        raise ValueError(f"{axis} {parameter:g}: overlapping cores or nonpositive width")
    middle = float(geometry(np.array([.5]))[0][0])+spacing
    left = np.where(t<.5,-middle/2,middle/2-gap)
    centers = np.stack((left,left+gap))
    widths = np.stack((cfg.nominal_width+h,cfg.nominal_width-h))
    x = np.linspace(-40e-6,40e-6,round(80e-6/cfg.transverse_step)+1)
    lower = np.searchsorted(x,centers-widths/2,side="left")
    upper = np.searchsorted(x,centers+widths/2,side="right")

    def profile(j,sides=(0,1)):
        index = np.full(x.shape,cfg.cladding_index)
        for side in sides:
            index[lower[side,j]:upper[side,j]] = cfg.core_index
        return index

    def port(j,side):
        return solver.fundamental_mode(profile(j,(side,)),cfg)[1]

    field = port(0,0).astype(complex)
    old = profile(0)
    dz = cfg.device_length/steps
    for j in range(1,steps):
        new = profile(j)
        field = solver.fd_bpm_tbc_step(field,(old+new)*.5,dz,cfg)
        old = new
    left,right = [np.trapezoid(port(-2,i).conj()*field) for i in (0,1)]
    target,other = abs(right)**2,abs(left)**2
    norm = float(np.trapezoid(abs(field)**2))
    if not np.isfinite((target,other,norm)).all():
        raise ArithmeticError(f"{axis} {parameter:g}: nonfinite BPM readout")
    return dict(target=target,other=other,window_norm=norm)


def scan(axis):
    output = d.HERE/axis
    with np.load(output/"geometry.npz") as a:
        trained = tuple(CubicHermiteSpline(a["xi"],a[k],a[k+"_prime"])
                        for k in ("gap","half_width"))
    ref = d.source(d.AXES[axis])

    def analytic_geometry(t):
        g = ref.sample(t,"smoothed")
        return g["gap"],g["half_width"]

    geometries = {"optimized":lambda t:tuple(c(t) for c in trained),"reference":analytic_geometry}
    solver = d.ports.SOLVER
    sweep = next(s for s in solver.physical_sweeps() if s.identifier==BPM_AXES[axis])
    values = sweep.values
    if axis=="wavelength":
        values = np.unique(np.r_[values,d.WAVELENGTH_UM*np.array([.7,1.3])])
    nominal = {"spacing":0.,"contrast":0.,"length":1.,"wavelength":d.WAVELENGTH_UM}[axis]
    csv_path = output/"bpm.csv"
    known = {}
    if csv_path.exists():
        with csv_path.open(encoding="utf-8",newline="") as file:
            for row in csv.DictReader(file):
                known[(row["design"],float(row["parameter"]),float(row["dx_nm"]))] = float(row["target"])
    write_header = not known
    with csv_path.open("a",encoding="utf-8",newline="") as file:
        for dx,steps in ((3.125,6400),(1.5625,12800)):
            for name,geometry in geometries.items():
                for value in sorted(values,key=lambda v:abs(v-nominal)):
                    key = (name,float(value),dx)
                    if key in known:
                        continue
                    if dx<3 and abs(value-nominal)>1e-10 and abs(known[name,float(value),3.125]-.99)>.001:
                        continue
                    observed = observe(axis,float(value),geometry,dx,steps)
                    row = dict(axis=axis,design=name,parameter=float(value),dx_nm=dx,steps=steps,**observed)
                    writer = csv.DictWriter(file,fieldnames=row)
                    if write_header:
                        writer.writeheader()
                        write_header = False
                    writer.writerow(row)
                    file.flush()
                    known[key] = row["target"]
                    print("BPM",json.dumps(row,allow_nan=False),flush=True)
    flag = output/"progress.json"
    state = json.loads(flag.read_text(encoding="utf-8"))
    state.update(status="complete",bpm_records=len(known))
    temp = output/"progress.json.tmp"
    temp.write_text(json.dumps(state,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(temp,flag)
