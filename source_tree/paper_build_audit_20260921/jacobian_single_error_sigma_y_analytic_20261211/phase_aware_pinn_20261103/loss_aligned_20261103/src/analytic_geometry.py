"""Same two TE0 modes and symmetric orthogonalization, exact overlap integrals.

All internal lengths are micrometres. No higher mode is added. The five
projection features have the same meaning/sign as geometry_layer.FEATURES.
For non-overlapping cores S depends on D,wL,wR; its mean-width derivative
supplies the antisymmetric width connection. No finite quadrature window or
uniform lookup table is used.
"""
from pathlib import Path
import os,sys,math
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
sys.dont_write_bytecode=True
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
import geometry_layer as reference

K0=2*math.pi/1.55
NCORE=1.516246
NCLAD=1.5
NREF=1.49575
NA2=NCORE*NCORE-NCLAD*NCLAD
LUM=2000.


class EvenRoot(torch.autograd.Function):
    @staticmethod
    def forward(ctx,V):
        u=V/(1+V)
        for _ in range(7):u=u+(V*torch.cos(u)-u)/(1+V*torch.sin(u))
        ctx.save_for_backward(V,u)
        return u
    @staticmethod
    def backward(ctx,grad):
        V,u=ctx.saved_tensors
        return grad*torch.cos(u)/(1+V*torch.sin(u))


def _parameter_like(value, reference):
    if isinstance(value, torch.Tensor):
        return value.to(dtype=reference.dtype, device=reference.device)
    return reference.new_tensor(value)


def mode(w):
    k0=_parameter_like(K0,w)
    na2=_parameter_like(NA2,w)
    nref=_parameter_like(NREF,w)
    nclad=_parameter_like(NCLAD,w)
    sqrt_na=torch.sqrt(na2)
    V=.5*k0*sqrt_na*w
    u=EvenRoot.apply(V)
    q=2*u/w
    decay=k0*sqrt_na*torch.sin(u)
    amp=torch.rsqrt(w/2+torch.sin(2*u)/(2*q)+torch.cos(u).square()/decay)
    boundary=amp*torch.cos(u)
    energy=(k0.square()*(nref.square()-nclad.square())-decay.square())/(2*k0*nref)
    return q,decay,boundary,energy


def sinhc(x):
    small=x.abs()<1e-3
    safe=torch.where(small,torch.ones_like(x),x)
    return torch.where(small,1+x*x/6+x**4/120+x**6/5040,torch.sinh(x)/safe)


def project(D,dw,mean=None,connection=True):
    if mean is None:mean=torch.full_like(D,2.,requires_grad=connection)
    if connection and not D.requires_grad:D=D.detach().requires_grad_(True)
    wl,wr=mean+dw,mean-dw
    if bool(((wl<=0)|(wr<=0)|(D<=mean)).any().detach()):
        raise ValueError('Retained isolated profiles require positive widths and nonoverlapping cores')
    ql,gl,cl,el=mode(wl);qr,gr,cr,er=mode(wr)
    gap=D-mean
    scale=cl*cr
    lefttail=scale*torch.exp(-gr*(gap+wl))/(gl+gr)
    righttail=scale*torch.exp(-gl*(gap+wr))/(gl+gr)
    coreL=scale*(torch.exp(-gr*gap)*(gr+gl)-torch.exp(-gr*(gap+wl))*(gr-gl))/(gr.square()+ql.square())
    coreR=scale*(torch.exp(-gl*gap)*(gl+gr)-torch.exp(-gl*(gap+wr))*(gl-gr))/(gl.square()+qr.square())
    z=.5*(gr-gl)*gap
    regular=z.abs()<20
    safez=torch.where(regular,z,torch.zeros_like(z))
    safeabs=torch.where(regular,torch.ones_like(z),z.abs())
    near=torch.exp(-.5*(gl+gr)*gap)*sinhc(safez)
    far=torch.exp(-torch.minimum(gl,gr)*gap)*(-torch.expm1(-2*safeabs))/(2*safeabs)
    middle=scale*gap*torch.where(regular,near,far)
    S=lefttail+coreL+middle+coreR+righttail
    # Power of the opposite isolated tail in each core.
    l_in_r=cl.square()*torch.exp(-2*gl*gap)*(-torch.expm1(-2*gl*wr))/(2*gl)
    r_in_l=cr.square()*torch.exp(-2*gr*gap)*(-torch.expm1(-2*gr*wl))/(2*gr)
    potential=K0*NA2/(2*NREF)
    mll=el-potential*l_in_r
    mrr=er-potential*r_in_l
    mlr=.5*((el+er)*S-potential*(coreL+coreR))
    plus=torch.rsqrt(1+S);minus=torch.rsqrt(1-S)
    a=.5*(plus+minus);b=.5*(plus-minus)
    kll=a*a*mll+2*a*b*mlr+b*b*mrr
    krr=b*b*mll+2*a*b*mlr+a*a*mrr
    klr=-(a*b*(mll+mrr)+(a*a+b*b)*mlr)
    kx=2*LUM*klr;delta=LUM*(krr-kll)
    if not connection:return kx,delta,S
    sd,sm=torch.autograd.grad(S.sum(),(D,mean),create_graph=True,retain_graph=True)
    den=torch.sqrt(1-S.square())
    bc=-sd/den
    bw=.5*sm/den
    return torch.stack((kx,delta,bc,torch.zeros_like(bc),bw),-1)


class AnalyticGeometryLayer(torch.nn.Module):
    def lookup(self,D_m,dw_m,*,strict=None,derivatives=False):
        D,dw=D_m*1e6,dw_m*1e6
        values=project(D,dw,connection=True)
        valid=torch.isfinite(values).all(dim=-1)
        if not bool(valid.all().detach()):raise ValueError('Nonfinite analytic projection')
        if derivatives:
            jd=[];jw=[]
            for j in range(5):
                a,b=torch.autograd.grad(values[...,j].sum(),(D_m,dw_m),
                    create_graph=True,retain_graph=True,allow_unused=True)
                jd.append(torch.zeros_like(D_m) if a is None else a)
                jw.append(torch.zeros_like(dw_m) if b is None else b)
            return values,valid,torch.stack(jd,-1),torch.stack(jw,-1)
        return values,valid

    # The reference implementation uses the identical public units and signs.
    from_geometry=reference.GeometryLayer.from_geometry

    @staticmethod
    def newton_data(D,dw,graph):
        k,de,_=project(D,dw,connection=False)
        kd,kw=torch.autograd.grad(k.sum(),(D,dw),create_graph=graph,retain_graph=True)
        dd,dwder=torch.autograd.grad(de.sum(),(D,dw),create_graph=graph,retain_graph=True)
        return k,de,kd,kw,dd,dwder

    def inverse_static(self,omega_real,Delta,iterations=4,*,strict=None):
        if bool(((omega_real<=0)|~torch.isfinite(omega_real)|~torch.isfinite(Delta)).any().detach()):
            raise ValueError('Positive finite real coupling is required')
        targetk,targetd=omega_real.detach(),Delta.detach()
        D=(reference.REFERENCE_D-torch.log(targetk/(2*reference.LENGTH*reference.REFERENCE_KAPPA))/reference.DECAY)*1e6
        dw=(targetd/(2*reference.LENGTH)+reference.OFFSET)/reference.WIDTH_G*1e6
        D=D.clamp_min(2.000001);dw=dw.clamp(-1.99999,1.99999)
        converged=False
        for _ in range(30):
            D=D.detach().requires_grad_(True);dw=dw.detach().requires_grad_(True)
            k,d,kd,kw,dd,dwd=self.newton_data(D,dw,False)
            r0,r1=k-targetk,d-targetd
            if float(torch.maximum(r0.abs(),r1.abs()).detach().max())<2e-10:
                converged=True;break
            determinant=kd*dwd-kw*dd
            sd=(dwd*r0-kw*r1)/determinant
            sw=(-dd*r0+kd*r1)/determinant
            scale=torch.ones_like(D)
            oldnorm=r0.square()+r1.square()
            for _ in range(16):
                trialD=(D-scale*sd).clamp_min(2.000001)
                trialw=(dw-scale*sw).clamp(-1.99999,1.99999)
                tk,td,_=project(trialD,trialw,connection=False)
                ok=((tk-targetk).square()+(td-targetd).square()<=oldnorm*(1+1e-12))
                if bool(ok.all().detach()):break
                scale=torch.where(ok,scale,scale/2)
            D,dw=trialD.detach(),trialw.detach()
        if not converged:
            k,d,_=project(D,dw,connection=False)
            error=torch.maximum(abs(k-targetk),abs(d-targetd))
            if float(error.detach().max())>1e-7:
                i=int(error.argmax())
                raise ValueError(f'No converged positive-width inverse at sample {i}: target_k={float(targetk[i]):.9g}, target_Delta={float(targetd[i]):.9g}, residual={float(error[i]):.9g}, D_um={float(D[i]):.9g}, dw_um={float(dw[i]):.9g}')
        # Two Newton corrections at a detached converged root reproduce
        # inverse-map derivatives through third order (Newton error squares
        # per correction). Thus mixed second derivatives needed by B remain
        # in the training graph, without unrolling the numerical root search.
        D=D.detach().requires_grad_(True);dw=dw.detach().requires_grad_(True)
        for _ in range(2):
            k,d,kd,kw,dd,dwd=self.newton_data(D,dw,True)
            r0,r1=k-omega_real,d-Delta
            determinant=kd*dwd-kw*dd
            D,dw=D-(dwd*r0-kw*r1)/determinant,dw-(-dd*r0+kd*r1)/determinant
        k,d,_=project(D,dw,connection=False)
        residual=torch.stack((k-omega_real,d-Delta),-1)
        return dict(D_m=D*1e-6,dw_m=dw*1e-6,kx=k,Delta=d,residual=residual,
                    valid=torch.isfinite(residual).all(dim=-1))


if __name__=='__main__':
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    for D,w in [(5.,0.),(5.8244192146,.6007795528),(16.52,1.88577),(16.5,1.99)]:
        v=project(torch.tensor([D],requires_grad=True),torch.tensor([w],requires_grad=True))
        exact=reference.exact_coefficients(D,w,384)
        print(D,w,'analytic',v.detach().numpy()[0],'quadrature',exact,'difference',v.detach().numpy()[0]-exact)
