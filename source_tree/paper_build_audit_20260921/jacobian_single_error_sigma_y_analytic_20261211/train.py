"""Launch one resource-matched PINN continuation per physical bias."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time

import device as d
import numpy as np
import psutil
import torch
import train_geometry as previous

SEED = previous.SEED
STEPS = 100000
Q_WEIGHT = 1e5
FD_STEP = .01
COLLOCATION = 512
CHECKPOINT_PERIOD = d.gd.original.CHECKPOINT_EVERY
OUTPUT_ROOT = d.HERE / d.device_response.RUN_DIRECTORY


class OutsideGeometry(ValueError):
    pass


def cpu_setup(core):
    process = psutil.Process()
    process.cpu_affinity([core])
    if process.cpu_affinity()!=[core]:
        raise RuntimeError(f"Unable to pin process {process.pid} to CPU {core}")
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)


def json_write(path, data):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(temp,path)


def torch_write(path,data):
    temp = path.with_suffix(".pt.tmp")
    torch.save(data,temp)
    os.replace(temp,path)


def state_copy(net):
    return {k:v.detach().clone() for k,v in net.state_dict().items()}


def config():
    return replace(previous.CONFIG, lambda_robust_detuning=0., lambda_robust_rabi=0.,
                   num_epochs=STEPS, num_points=COLLOCATION)


def combine_seeds(a,b):
    def cat(x,y):
        return torch.cat((x,y))
    return (tuple(cat(x,y) for x,y in zip(a[0],b[0])), cat(a[1],b[1]),cat(a[2],b[2]),
            tuple(cat(x,y) for x,y in zip(a[3],b[3])))


def resources(g, budget):
    D,h,dp,_ = g
    slope = float(dp.detach().abs().max()/2000)
    min_gap = float(D.detach().min()-2)
    min_width = float(2-h.detach().abs().max())
    if not (math.isfinite(slope) and min_width>0 and min_gap>=d.FLOORS[budget]-1e-10
            and slope<=d.SLOPE_LIMIT):
        raise OutsideGeometry(f"{budget}: gap={min_gap:.8g} um, width={min_width:.8g} um, slope={slope:.8g}")
    return dict(max_centerline_slope=slope,min_edge_gap_um=min_gap,min_width_um=min_width)


def objective(net, dev, axis, collocation):
    gd = d.gd
    cfg = dev.config
    ns = len(collocation)
    seed = combine_seeds(dev.seed(collocation,True),dev.robust_seed)
    s = torch.cat((collocation,dev.robust_coordinate)).detach().requires_grad_()
    joint = dev.fields(net,s)
    shape = dev.shape(joint,s,seed,True)
    shift = dev.area_shift(dev.fields(net,dev.area_coordinate))
    geo = dev.geometry(shape,shift)
    admissible = resources(geo,dev.budget)
    xi = s.detach().flatten()/cfg.T
    projected = d.project(geo,xi)
    omega_x,omega_y,delta_g = projected[:ns].unbind(-1)
    scale = joint["scale"]
    first = {k:gd.derivative(joint[k],s,scale=scale) for k in d.CONTROL_KEYS}
    theta_prime,beta_prime = (first[k][:ns] for k in ("theta","beta"))
    angles = {k:joint[k][:ns] for k in ("theta","beta")}
    terms = gd.dynamics(angles,theta_prime,beta_prime,omega_x.view(-1,1)/cfg.tf,
                        delta_g.view(-1,1)/cfg.tf,omega_y.view(-1,1)/cfg.tf,"regular")
    dynamics = cfg.lambda_dynamics * (5*gd.residual_loss(terms["theta"],cfg.use_huber)
                                        +gd.residual_loss(terms["beta"],cfg.use_huber))
    delta_dd,omega_dd = (gd.derivative(first[k],s,scale=scale)[:ns] for k in ("delta","omega"))
    theta = angles["theta"]
    regularization = (
        1e6*torch.relu(-theta_prime).square().mean()
        +1e7*(torch.relu(-theta).mean()+torch.relu(theta-torch.pi).mean())
        +cfg.lambda_delta_dd*delta_dd.square().mean()
        +cfg.lambda_delta_max*joint["delta"][:ns].abs().max()
        +cfg.lambda_rabi_curvature*omega_dd.square().mean()
        +cfg.lambda_l2*sum(p.square().sum() for p in net.parameters())
    )
    nominal = projected[ns:]
    diffusion, _ = d.project_derivatives(tuple(v[ns:] for v in geo), xi[ns:], nominal, axis)
    state,tangent = d.propagate(nominal,1/len(nominal),diffusion)
    q = d.transverse_response(state,tangent)
    total = dynamics+regularization+Q_WEIGHT*q
    return total, {
        "loss":float(total.detach()),"dynamics":float(dynamics.detach()),
        "regularization":float(regularization.detach()),"robustness":Q_WEIGHT*float(q.detach()),
        "q":float(q.detach()),"closed_target":float(state[0].detach().abs().square()),
        "spacing_shift_um":float(shift.detach()),**admissible,
    }


def verify(dev,net,axis,points=12800):
    t = d.grid(points)
    geo = dev.sample(net,t)
    admissible = resources(geo,dev.budget)
    checked = d.project(geo,t).detach()
    coarse = d.jacobian(geo,t,checked,axis,.02).detach()
    fine = d.jacobian(geo,t,checked,axis,.01).detach()
    difference = float((fine-coarse).norm()/fine.norm().clamp_min(1e-13))
    analytic, _ = d.project_derivatives(geo, t, checked, axis)
    analytic = analytic.detach()
    jacobian_error = float((analytic - fine).norm() / analytic.norm().clamp_min(1e-13))
    state,tangent = d.propagate(checked,1/points,analytic)
    epsilon = .005
    plus = d.propagate(d.project(geo,t,axis,epsilon).detach(),1/points)
    minus = d.propagate(d.project(geo,t,axis,-epsilon).detach(),1/points)
    direct = (plus-minus)/(2*epsilon)
    tangent_difference = float((tangent-direct).norm()/direct.norm().clamp_min(1e-13))
    q_closed = float(d.transverse_response(state,tangent))
    q_direct = float(d.transverse_response(state,direct))
    result = dict(area_over_pi=float(checked[:,0].mean()/np.pi),
                  target_area_over_pi=dev.target_area/np.pi,
                  transverse_area_over_pi=float(torch.hypot(checked[:,0],checked[:,1]).mean()/np.pi),
                  closed_target=float(state[0].abs().square()), q=q_closed, q_direct=q_direct,
                   jacobian_step_relative_change=difference,
                   analytic_jacobian_relative_error=jacobian_error,
                   state_derivative_relative_change=tangent_difference,
                  unit_norm_error=float(abs(state.abs().square().sum()-1)),**admissible)
    if (abs(result["area_over_pi"]-result["target_area_over_pi"])>1e-5
            or result["unit_norm_error"]>5e-10 or difference>1e-5
             or jacobian_error>1e-5 or tangent_difference>1e-3
             or abs(q_closed-q_direct)>max(1e-9,1e-3*q_closed)):
        raise ArithmeticError(f"Dense verification failed for {axis}: {result}")
    return result


def endpoints(dev,net):
    s = torch.tensor([[0.],[dev.config.T]],requires_grad=True)
    a = dev.fields(net,s)
    read = {k:a[k].detach().flatten().tolist() for k in d.CONTROL_KEYS}
    np.testing.assert_allclose(read["theta"],[0,np.pi],rtol=0,atol=1e-12)
    np.testing.assert_allclose(read["beta"],[-np.pi/2,-np.pi/2],rtol=0,atol=1e-12)
    np.testing.assert_allclose(read["omega"],[0,0],rtol=0,atol=1e-12)
    for k in ("theta","omega"):
        rate = d.gd.derivative(a[k],s,scale=a["scale"]).detach().flatten().tolist()
        np.testing.assert_allclose(rate,[0,0],rtol=0,atol=1e-12)
    return read


def load_seed():
    net = d.make_model()
    net.load_state_dict(torch.load(d.CHECKPOINT/"model.pt",weights_only=True))
    return net


def preflight(core):
    cpu_setup(core)
    report = {}
    configs = {k:d.Device(k,config()) for k in ("omega","delta")}
    for axis,budget in d.AXES.items():
        net = load_seed()
        dev = configs[budget]
        dense = verify(dev,net,axis)
        regular = d.grid(COLLOCATION).view(-1,1)*dev.config.T
        loss,scalars = objective(net,dev,axis,regular)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
        report[axis] = dict(budget=budget,dense=dense,steps_zero=scalars,gradient_norm=grad,
                            endpoints=endpoints(dev,net))
        print(axis,json.dumps(report[axis],allow_nan=False),flush=True)
    manifest = dict(step_budget=STEPS, sensitivity_weight=Q_WEIGHT,
                     device_derivative_method=d.device_response.METHOD,
                     finite_difference_validation_step=FD_STEP,
                    checkpoint_sha256=sha256((d.CHECKPOINT/"model.pt").read_bytes()).hexdigest(),
                    source_sha256={k:sha256((d.HERE/k).read_bytes()).hexdigest()
                                    for k in ("device.py","train.py","bpm_scan.py","analytic_device_response.py")},
                    original_configuration=asdict(config()),axes=report)
    OUTPUT_ROOT.mkdir(exist_ok=True)
    json_write(OUTPUT_ROOT/"preflight.json",manifest)


def export(dev,net,output):
    t = torch.linspace(0,1,12801)
    g = dev.sample(net,t)
    np.savez_compressed(output/"geometry.npz",xi=t.numpy(),
                        **dict(zip(d.GEOMETRY_KEYS,(v.numpy()*d.MU for v in g))))
    torch_write(output/"model.pt",state_copy(net))


def train(args):
    cpu_setup(args.cpu)
    axis = args.stage
    budget = d.AXES[axis]
    output = OUTPUT_ROOT/axis
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((OUTPUT_ROOT/"preflight.json").read_text(encoding="utf-8"))
    for name,digest in manifest["source_sha256"].items():
        if sha256((d.HERE/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError(f"{name} changed after the verified preflight")
    if sha256((d.CHECKPOINT/"model.pt").read_bytes()).hexdigest()!=manifest["checkpoint_sha256"]:
        raise RuntimeError("The starting checkpoint changed after preflight")
    dev = d.Device(budget,config())
    net = load_seed()
    optimizer = torch.optim.Adam(net.parameters(),lr=d.gd.original.INITIAL_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,mode="min",factor=.5,patience=d.gd.original.PLATEAU_EPOCHS-1,
        threshold=dev.config.early_stopping_min_delta,threshold_mode="abs",
        min_lr=d.gd.original.MIN_LR)
    resume = output/"progress.pt"
    update = rejected = best_step = 0
    best_loss = manifest["axes"][axis]["steps_zero"]["loss"]
    best_state = state_copy(net)
    if resume.exists():
        previous_run = torch.load(resume,weights_only=True)
        net.load_state_dict(previous_run["model"])
        optimizer.load_state_dict(previous_run["optimizer"])
        scheduler.load_state_dict(previous_run["scheduler"])
        torch.set_rng_state(previous_run["rng"])
        update,rejected,best_step,best_loss,best_state = (
            previous_run[k] for k in ("updates","rejected","best_step","best_loss","best_model"))
    fixed = d.grid(COLLOCATION).view(-1,1)*dev.config.T
    start = time.perf_counter()
    rollback = state_copy(net)
    report = {}
    while update<args.steps:
        s = d.gd.core.time_sample_stratified(torch.tensor(dev.config.T),COLLOCATION,
                                            requires_grad=False,dtype=torch.float64)
        try:
            total,metrics = objective(net,dev,axis,s)
        except OutsideGeometry:
            net.load_state_dict(rollback)
            rate = optimizer.param_groups[0]["lr"]
            if rate<=d.gd.original.MIN_LR:
                raise
            optimizer.param_groups[0]["lr"] = max(d.gd.original.MIN_LR,rate*.5)
            rejected += 1
            continue
        if not math.isfinite(metrics["loss"]):
            raise FloatingPointError(f"{axis}: nonfinite loss at update {update}")
        report = dict(axis=axis,budget=budget,pid=os.getpid(),cpu=psutil.Process().cpu_affinity(),
                      updates=update+1,max_updates=args.steps,rejected=rejected,
                      lr=optimizer.param_groups[0]["lr"],sensitivity_weight=Q_WEIGHT,
                      area_target_over_pi=dev.target_area/np.pi,
                      seconds_this_session=time.perf_counter()-start,**metrics)
        if (update+1)%CHECKPOINT_PERIOD==0 or update+1==args.steps:
            _,validation = objective(net,dev,axis,fixed)
            if validation["loss"]<best_loss:
                dense = verify(dev,net,axis)
                best_loss,best_step,best_state = validation["loss"],update,state_copy(net)
                report["selected_dense"] = dense
            report.update(validation_loss=validation["loss"],best_step=best_step)
        rollback = state_copy(net)
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        gradient = torch.nn.utils.clip_grad_norm_(net.parameters(),dev.config.clip_norm,error_if_nonfinite=True)
        optimizer.step()
        scheduler.step(metrics["loss"])
        update += 1
        if update<=5 or update%25==0 or update==args.steps:
            summary = dict(report,gradient_norm=float(gradient),status="training")
            json_write(output/"progress.json",summary)
            with (output/"history.jsonl").open("a",encoding="utf-8") as file:
                file.write(json.dumps(summary,allow_nan=False)+"\n")
            print(json.dumps(summary,allow_nan=False),flush=True)
        if update%CHECKPOINT_PERIOD==0 or update==args.steps:
            try:
                resources(dev.sample(net,d.grid(2048)),dev.budget)
            except OutsideGeometry:
                net.load_state_dict(rollback)
                optimizer.param_groups[0]["lr"] = max(d.gd.original.MIN_LR,
                                                      optimizer.param_groups[0]["lr"]*.5)
            torch_write(resume,dict(model=state_copy(net),optimizer=optimizer.state_dict(),
                                    scheduler=scheduler.state_dict(),rng=torch.get_rng_state(),
                                    updates=update,rejected=rejected,best_step=best_step,
                                    best_loss=best_loss,best_model=best_state))
    net.load_state_dict(best_state)
    final = verify(dev,net,axis)
    export(dev,net,output)
    json_write(output/"completed_training.json",dict(axis=axis,selected_step=best_step,
                    fixed_validation_loss=best_loss,initial=manifest["axes"][axis]["dense"],
                    final=final,endpoints=endpoints(dev,net),progress=report))
    json_write(output/"progress.json",dict(report,status="training_complete",final=final))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=("preflight",*d.AXES))
    p.add_argument("--cpu",type=int,required=True)
    p.add_argument("--steps",type=int,default=STEPS)
    args = p.parse_args()
    if args.stage=="preflight":
        preflight(args.cpu)
    else:
        if not (OUTPUT_ROOT/args.stage/"completed_training.json").is_file():
            train(args)
        else:
            cpu_setup(args.cpu)
        if args.steps==STEPS:
            import bpm_scan

            source_directory = d.HERE
            try:
                # The existing BPM entry point locates the export through device.HERE.
                d.HERE = OUTPUT_ROOT
                bpm_scan.scan(args.stage)
            finally:
                d.HERE = source_directory
