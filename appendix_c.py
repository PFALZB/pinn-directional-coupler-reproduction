"""Appendix C. All sensitivity columns use Table II units (x 1e5)."""
import csv
import sys
from reproduce import ROOT, CODE
import numpy as np
import torch

sys.path.insert(0, str(CODE))
import device as d

torch.set_num_threads(1)

# Evaluate the local transition densities with two Gauss nodes per slice.
def kernel(v):
 x,y,z=v.numpy().T;n=len(x);k=x+1j*y
 h=np.array([[z,k],[k.conj(),-z]]).transpose(2,0,1)
 r=np.linalg.norm(v.numpy(),axis=1)
 def U(c):
  l=c/(2*n)
  return np.cos(l*r)[:,None,None]*np.eye(2)-1j*(l*np.sinc(l*r/np.pi))[:,None,None]*h
 data=[np.eye(2,dtype=complex)]
 for u in U(1)[:-1]:data.append(u@data[-1])
 kernels=[]
 for c in [.5-.5/np.sqrt(3),.5+.5/np.sqrt(3)]:
  a,b=(U(c)@np.array(data))[:,:,1].T
  kernels.append(-.5j*np.stack([a*a-b*b,-1j*(a*a+b*b),-2*a*b],axis=1))
 return np.mean(kernels,axis=0)


def evaluate(array, axis):
    t = d.grid(array.shape[1])
    geo = tuple(torch.tensor(row) for row in array)
    v = d.project(geo, t).detach()
    x, y = v.numpy()[:, :2].T
    dx, dy, dz = d.project_derivatives(geo, t, v, axis)[0].detach().numpy().T
    mag = x*x + y*y
    h = (x*dx + y*dy)/mag
    k = (x*dy - y*dx)/mag
    a, b, c = kernel(v).T
    f, g = a*x + b*y, b*x - a*y
    det = (c*dz).mean()
    parts = np.array([h.mean()*f.mean(), ((h-h.mean())*f).mean(), (k*g).mean()])
    coupling = parts.sum()
    cross = 2*(parts*det.conjugate()).real
    q = abs(coupling + det)**2
    np.testing.assert_allclose(q, abs((a*dx+b*dy+c*dz).mean())**2, atol=1e-14)
    ratio = np.linalg.norm(np.sqrt(mag)*k)/np.linalg.norm(dz)
    return [1e5*u for u in (abs(coupling)**2, abs(det)**2, *cross, q)] + [ratio]


if __name__ == "__main__":
    output = ROOT / "work/appendix_c.csv"
    output.parent.mkdir(exist_ok=True)
    with np.load(ROOT / "config/appendix_profiles.npz") as profiles, output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["name","axis","coupling","detuning","C1","C2","C3","Q","phase_ratio"])
        for axis in ("contrast", "wavelength"):
            ratios = []
            for name in sorted(profiles):
                values = evaluate(profiles[name], axis)
                writer.writerow([name, axis, *values])
                ratios.append(values[-1])
                assert values[3] < 0 and values[3]+values[4] < 0
                if name in ("Green", "Blue-"+axis.title(), "Bi-high" if axis=="contrast" else "Bi-low"):
                    print(name, *(format(x, ".2f") for x in values[:-1]))
            print(axis, "median", format(np.median(ratios), ".2%"))
