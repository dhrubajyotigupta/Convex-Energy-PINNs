"""Mixed strong-form thermo-elastoplastic PINN with Kelvin stress and strain.

The auxiliary stress supplies first-order equilibrium residuals.
The J2 returned stress supplies constitutive consistency and physical traction.
Previous plastic history is held fixed during optimization. Spatial history and temperature gradients enter independent equilibrium diagnostics.
"""
from dataclasses import dataclass, fields
import math
import numpy as np
import torch
from mechanical_material import MechanicalMaterial
from j2_torch import j2_return, kelvin_to_matrix, von_mises
from mechanics_vanilla_datagen import VOLS, TOPS, SIDES, NORMALS, DIMS, VOLUME_M3

S2 = math.sqrt(2.)
DEFAULT_WEIGHTS = dict(eq=1., const=10., bc_const=5., top=1., sides=1.)
MONITOR_WEIGHTS = dict(eq=1., top=5., sides=5.)

## Material evaluation

class NoSyncMaterial(MechanicalMaterial):
    def __init__(self, dtype=None):
        super().__init__(dtype=dtype)
        self._kappa_max_host=float(self.plastic_strain_knots[-1].detach().cpu())

    def _flow_indices(self, T, kappa):
        """Broadcast inputs and find temperature/plastic-strain table segments."""
        kappa = torch.as_tensor(kappa, dtype=T.dtype, device=T.device)
        t, k = torch.broadcast_tensors(self.effective_temperature(T) - 273.15,
                                       kappa)
        ti, tw = self._interval(self.flow_temp_C, t)
        kclip = k.clamp(max=self._kappa_max_host)
        ki, _ = self._interval(self.plastic_strain_knots, kclip)
        dk = kclip - self.plastic_strain_knots[ki]
        return k, ti, tw, ki, dk


## Stress-only radial return

def j2_stress_only(strain, T, ep_old, kappa_old, material):
    """Vectorized exact radial return, without Newton iterations.

    All quantities are DIMENSIONAL except strain and kappa (both unitless).
    T: (N,) kelvin, strain/ep_old: (N,6), kappa_old: (N,).
    The returned state is provisional: NEVER update old history per epoch.
    """
    T = T.reshape(-1)
    kappa_old = kappa_old.reshape(-1)
    K, G = material.elastic_moduli(T)
    eps_th = material.thermal_strain(T)

    identity = strain.new_tensor((1., 1., 1., 0., 0., 0.))
    e_trial = strain - ep_old - eps_th[:, None] * identity
    tr = e_trial[:, :3].sum(dim=1)
    dev_e = e_trial - (tr / 3.0)[:, None] * identity
    s_trial = (2.0 * G)[:, None] * dev_e
    # Smooth ONLY the norm at exactly zero deviatoric stress.
    # The raw Euclidean norm has an undefined second derivative at zero and can produce NaNs in displacement-only PINNs (which differentiate stress spatially).
    # The correction is <= 1e-6 Pa in float64 and <= 1 Pa in float32, negligible against the tabulated ~MPa flow stresses.
    # The adjusted norm is zero at s_trial=0; the returned elastic stress remains EXACT.
    norm_epsilon = 1e-6 if strain.dtype == torch.float64 else 1.0
    q_trial = torch.sqrt(1.5 * s_trial.square().sum(dim=1)
                         + norm_epsilon**2) - norm_epsilon
    f_trial = q_trial - material.yield_stress(T, kappa_old)
    plastic = f_trial > 0.0

    # Invert 3G*kappa + sigma_Y(T,kappa) exactly on each linear branch.
    knots = material.plastic_strain_knots
    sigma_knots = material.yield_stress(T[:, None], knots[None, :])
    rhs = q_trial + 3.0 * G * kappa_old
    mapped = 3.0 * G[:, None] * knots[None, :] + sigma_knots
    idx = ((mapped <= rhs[:, None]).sum(dim=1) - 1).clamp(0, knots.numel() - 1)
    row = torch.arange(len(T), device=T.device)
    left_k = knots[idx]
    left_stress = sigma_knots[row, idx]
    next_idx = idx.clamp(max=knots.numel() - 2)
    H = ((sigma_knots[row, next_idx + 1] - sigma_knots[row, next_idx]) /
         (knots[next_idx + 1] - knots[next_idx]))
    H = torch.where(idx == knots.numel() - 1, 0.0, H)
    k_new_trial = left_k + (rhs - 3.0 * G * left_k - left_stress) / (3.0 * G + H)
    delta_gamma = torch.where(plastic, (k_new_trial - kappa_old).clamp_min(0.0),
                              torch.zeros_like(q_trial))

    # q_trial is exactly zero under hydrostatic loading; then dg is zero too.
    q_safe = torch.where(q_trial > 0, q_trial, torch.ones_like(q_trial))
    stress = (K * tr)[:, None] * identity + (1.0 - 3.0 * G * delta_gamma / q_safe)[:, None] * s_trial
    return stress



## Fixed pointwise history

@dataclass
class Prepared:
    X: torch.Tensor
    T: torch.Tensor
    dT: torch.Tensor
    ep: torch.Tensor
    kappa: torch.Tensor
    dep: torch.Tensor
    dk: torch.Tensor
    work: torch.Tensor  # cumulative integrated flow-work density, J/m^3

    def take(self, idx):
        return Prepared(*(getattr(self,f.name)[idx] for f in fields(self)))

    def cpu(self):
        return {f.name:getattr(self,f.name).detach().cpu() for f in fields(self)}

    @classmethod
    def from_cpu(cls, payload, device):
        return cls(**{k:v.to(device) for k,v in payload.items()})


def pack(data, names):
    start=0; sl={}
    for k in names:
        end=start+len(data[k].X); sl[k]=slice(start,end); start=end
    return Prepared(*(torch.cat([getattr(data[k],f.name) for k in names])
                      for f in fields(Prepared))), sl


## Mixed strong-form residuals

class MixedPhysics:
    def __init__(self, material, lc=1.5e-3, uc=1e-4, stress_scale=2e8):
        self.material=material
        self.lc,self.uc,self.s0=map(float,(lc,uc,stress_scale))

    @staticmethod
    def grad(y,X,create_graph):
        return torch.autograd.grad(y.sum(),X,create_graph=create_graph,
                                   retain_graph=True)[0]

    def prepare(self, coords, thermal, t, device, dtype=torch.float32,
                history=None, history_gradients=True):
        out={}
        for name,a in coords.items():
            X=(torch.as_tensor(a,device=device,dtype=dtype)/self.lc).detach()
            n=len(X); lift=history_gradients and name in VOLS
            if lift:
                with torch.enable_grad():
                    xyz=(X*self.lc).detach().requires_grad_(True)
                    T=thermal.temperature(xyz,float(t),with_grad=True).reshape(-1)
                    dT=self.grad(T,xyz,False)*self.lc if T.requires_grad else torch.zeros_like(X)
            else:
                T=thermal.temperature(X*self.lc,float(t)).reshape(-1)
                dT=torch.zeros_like(X)
            if history is None:
                ep=X.new_zeros((n,6)); k=X.new_zeros(n)
                dep=X.new_zeros((n,6,3)); dk=torch.zeros_like(X); work=X.new_zeros(n)
            else:
                h=history[name]
                if not torch.equal(h.X,X): raise ValueError(f'Anchor change: {name}')
                ep,k,dep,dk,work=h.ep,h.kappa,h.dep,h.dk,h.work
            out[name]=Prepared(X,T.detach(),dT.detach(),ep,k,dep,dk,work)
        return out

    def mixed_field(self,model,p,*,graph=True,lift=False,stress_only=False):
        X=p.X.detach().requires_grad_(True)
        u,s=model(X)
        du=torch.stack([self.grad(u[:,j],X,graph) for j in range(3)],dim=1)*(self.uc/self.lc)
        e=torch.stack((du[:,0,0],du[:,1,1],du[:,2,2],
            (du[:,1,2]+du[:,2,1])/S2,(du[:,0,2]+du[:,2,0])/S2,
            (du[:,0,1]+du[:,1,0])/S2),dim=1)
        if lift:
            dx=X-p.X
            T=p.T+(p.dT*dx).sum(1)
            ep=p.ep+(p.dep*dx[:,None,:]).sum(2)
            k=p.kappa+(p.dk*dx).sum(1)
        else: T,ep,k=p.T,p.ep,p.kappa
        st=j2_stress_only(e,T,ep,k,self.material) if stress_only else j2_return(e,T,ep,k,self.material)
        return X,u,s,e,st

    def field(self,model,p,*,graph=True,lift=False):
        X,u,_,e,st=self.mixed_field(model,p,graph=graph,lift=lift)
        return X,u,e,st

    def divergence(self,X,s,*,graph):
        d=[self.grad(s[:,j],X,graph) for j in range(6)]
        return torch.stack((d[0][:,0]+(d[5][:,1]+d[4][:,2])/S2,
            d[1][:,1]+(d[5][:,0]+d[3][:,2])/S2,
            d[2][:,2]+(d[4][:,0]+d[3][:,1])/S2),dim=1)

    @staticmethod
    def traction(s,face):
        ax,sign=NORMALS[face]
        return kelvin_to_matrix(s)[:,:,ax]*sign

    @staticmethod
    def ms(x): return x.square().mean()

    @staticmethod
    def pack_training(data):
        return pack(data,VOLS),pack(data,(*TOPS,*SIDES))

    def loss(self,model,data,masses,weights=None,*,training=True,packed=None,direct_j2_traction=False):
        """Physical-volume/area weighted MSE, with two packed point batches.
        Temperature and old history values are frozen; no spatial derivative of the J2 return is needed for training.
        Direct J2 traction is a fixed half/half blend, preserving the total boundary weight.
        """
        w=DEFAULT_WEIGHTS if weights is None else weights
        (v,vs),(b,bs)=self.pack_training(data) if packed is None else packed
        X,_,s,_,sr=self.mixed_field(model,v,graph=training,stress_only=True)
        r=self.divergence(X,s,graph=training)
        c=s-sr/self.s0
        out={'eq':sum(masses[k]*self.ms(r[vs[k]]) for k in VOLS),
             'const':sum(masses[k]*self.ms(c[vs[k]]) for k in VOLS)}
        _,_,sb,_,rb=self.mixed_field(model,b,graph=training,stress_only=True)
        rb=rb/self.s0; cb=sb-rb
        for group,names in [('top',TOPS),('sides',SIDES)]:
            pred=sum(masses[k]*self.ms(self.traction(sb[bs[k]],k)) for k in names)
            ret=sum(masses[k]*self.ms(self.traction(rb[bs[k]],k)) for k in names) if direct_j2_traction else pred
            out[group]=0.5*(pred+ret) if direct_j2_traction else pred
            out['bc_const_'+group]=sum(masses[k]*self.ms(cb[bs[k]]) for k in names)
        out['bc_const']=0.5*(out['bc_const_top']+out['bc_const_sides'])
        out['weighted']=sum(w[k]*out[k] for k in DEFAULT_WEIGHTS)
        return out

    def flow_work(self,p,st):
        return self.material.plastic_work_increment(p.T,p.kappa,st.delta_gamma)

    @torch.enable_grad()
    def diagnostics(self,model,data,masses):
        """All points of the supplied independent bank, no random subsampling.
        The equilibrium diagnostic uses physical returned stress.
        The six virtual fields vanish at the bottom and remain valid during release.
        """
        p,sl=pack(data,VOLS)
        X,u,s,e,st=self.mixed_field(model,p,graph=True,lift=True)
        sr=st.stress/self.s0
        rr=self.divergence(X,sr,graph=False).detach()
        rp=self.divergence(X,s,graph=False).detach()
        with torch.no_grad():
            sr=sr.detach(); work=self.flow_work(p,st)
            vm=von_mises(st.stress); sy=self.material.yield_stress(p.T,st.kappa)
            y=(vm-sy).clamp_min(0)
            finite=all(bool(torch.isfinite(q).all()) for q in (u,e,s,sr,st.ep,st.kappa,work,rr,rp))
            def integ(a): return sum(masses[k]*a[sl[k]].double().mean() for k in VOLS)
            def sq(a): return float(integ(a.square().mean(1)))
            eqr=sq(rr)
            eqp=sq(rp); mismatch=sq(s.detach()-sr)
            # Six independent low-order clamped virtual fields: v_i=z/Lz*e_i
            # and v_i=(x/Lx-1/2)*z/Lz*e_i, diagnostic only.
            sig=kelvin_to_matrix(st.stress.detach())
            x=p.X*self.lc; l=x.new_tensor(DIMS)
            weak=[]
            for i in range(3):
                weak.append(float(integ(sig[:,i,2]/l[2]))*VOLUME_M3*self.uc)
                weak.append(float(integ(sig[:,i,0]*x[:,2]/(l[0]*l[2])+
                          sig[:,i,2]*(x[:,0]/l[0]-.5)/l[2]))*VOLUME_M3*self.uc)
            d=dict(eq_pred_rms_MPa_mm=math.sqrt(eqp)*self.s0/self.lc/1e9,
                   constit_rms_MPa=math.sqrt(mismatch)*self.s0/1e6,
                   constit_mismatch_div_rms_MPa_mm=math.sqrt(sq(rp-rr))*self.s0/self.lc/1e9,
                   eq_J2_rms_MPa_mm=math.sqrt(eqr)*self.s0/self.lc/1e9,
                   plastic_volume_pct=100*float(integ((st.kappa>1e-4).float())),
                   new_flow_volume_pct=100*float(integ((st.delta_gamma>1e-7).float())),
                   cool_plastic_volume_pct=100*float(integ(((p.T<350)&(st.kappa>1e-4)).float())),
                   cool_new_flow_volume_pct=100*float(integ(((p.T<350)&(st.delta_gamma>1e-7)).float())),
                   mean_kappa=float(integ(st.kappa)),max_kappa=float(st.kappa.max()),
                   min_delta_kappa=float((st.kappa-p.kappa).min()),
                   max_yield_violation_Pa=float(y.max()),
                   max_abs_trace_ep=float(st.ep[:,:3].sum(1).abs().max()),
                   min_flow_work_density=float(work.min()),
                   incremental_flow_work_J=float(integ(work))*VOLUME_M3,
                   cumulative_flow_work_J=float(integ(p.work+work))*VOLUME_M3,
                   weak_virtual_work_J=weak,weak_rms_work_J=math.sqrt(sum(q*q for q in weak)/6),
                   finite=finite,volume_points=len(X))
            admissible=bool((y<=torch.maximum(sy*1e-5,sy.new_tensor(200.))).all())
            d['constitutive_state_pass']=finite and admissible and d['min_delta_kappa']>=-1e-8 and d['max_abs_trace_ep']<=1e-6 and d['min_flow_work_density']>=-1e-4
        b,bs=pack(data,(*TOPS,*SIDES,'bottom'))
        _,ub,sb,_,ret=self.mixed_field(model,b,graph=False)
        with torch.no_grad():
            rb=ret.stress/self.s0; tc={}; pc={}; bc={}; force=torch.zeros(3,device=b.X.device,dtype=torch.float64); moment=force.clone()
            totalarea=0.; traction_force_norm=0.
            for k in (*TOPS,*SIDES,'bottom'):
                ii=bs[k]; pr=self.traction(rb[ii],k)
                tc[k]=float(self.ms(pr))
                pc[k]=float(self.ms(self.traction(sb[ii],k)))
                bc[k]=float(self.ms(sb[ii]-rb[ii]))
                ax,_=NORMALS[k]; area=float(VOLUME_M3/DIMS[ax]); area*=masses[k] if k in TOPS else 1.
                t=pr.double()*self.s0; x=b.X[ii].double()*self.lc-t.new_tensor(DIMS)/2
                force+=area*t.mean(0); moment+=area*torch.linalg.cross(x,t,dim=1).mean(0)
                totalarea+=area; traction_force_norm+=area*float(torch.linalg.vector_norm(t,dim=1).mean())
            top=sum(masses[k]*tc[k] for k in TOPS); sides=sum(masses[k]*tc[k] for k in SIDES)
            d.update(score=eqr+top+sides,eq=eqr,top=top,sides=sides,
                     physical_score=eqr+5*top+5*sides,
                     top_pred_rms_MPa=math.sqrt(sum(masses[k]*pc[k] for k in TOPS))*self.s0/1e6,
                     max_side_pred_rms_MPa=max(math.sqrt(pc[k]) for k in SIDES)*self.s0/1e6,
                     bc_const_rms_MPa=math.sqrt(0.5*(sum(masses[k]*bc[k] for k in TOPS)+sum(masses[k]*bc[k] for k in SIDES)))*self.s0/1e6,
                     tractions_pred_MPa={k:math.sqrt(v)*self.s0/1e6 for k,v in pc.items()},
                     top_J2_rms_MPa=math.sqrt(top)*self.s0/1e6,
                     max_side_J2_rms_MPa=max(math.sqrt(tc[k]) for k in SIDES)*self.s0/1e6,
                     tractions_J2_MPa={k:math.sqrt(v)*self.s0/1e6 for k,v in tc.items()},
                     bottom_displacement_max_um=float(ub[bs['bottom']].abs().max())*self.uc*1e6,
                     net_force_N=force.cpu().tolist(),net_moment_Nm=moment.cpu().tolist(),
                     force_imbalance_fraction=float(force.norm())/max(traction_force_norm,1e-12),
                     moment_imbalance_fraction=float(moment.norm())/max(traction_force_norm*float(max(DIMS)),1e-12))
            d['finite']=d['finite'] and all(bool(torch.isfinite(q).all()) for q in (ub,sb,rb,ret.ep,ret.kappa))
        return d

    @torch.enable_grad()
    def commit(self,model,data,*,history_gradients=True,chunk=4096):
        """Chunking here is inference only; all anchors updated exactly once."""
        out={}
        for name,p in data.items():
            parts=[]; lift=history_gradients and name in VOLS
            for i in range(0,len(p.X),chunk):
                q=p.take(slice(i,i+chunk))
                X,u,e,st=self.field(model,q,graph=lift,lift=lift)
                if lift:
                    dep=torch.stack([self.grad(st.ep[:,j],X,False) for j in range(6)],dim=1)
                    dk=self.grad(st.kappa,X,False)
                else: dep=torch.zeros_like(q.dep); dk=torch.zeros_like(q.dk)
                with torch.no_grad():
                    work=self.flow_work(q,st)
                    sy=self.material.yield_stress(q.T,st.kappa)
                    violation=(von_mises(st.stress)-sy).clamp_min(0)
                    if not all(bool(torch.isfinite(a).all()) for a in (st.stress,st.ep,st.kappa,dep,dk,work)):
                        raise FloatingPointError(f'Nonfinite constitutive history at {name}')
                    tol=torch.maximum(sy*1e-5,sy.new_tensor(200.))
                    flags={'kappa_decrease':st.kappa<q.kappa-1e-8,
                           'plastic_trace':st.ep[:,:3].sum(1).abs()>1e-6,
                           'negative_work':work< -1e-4,'yield_violation':violation>tol}
                    if bool(torch.stack(list(flags.values())).any()):
                        counts={k:int(v.sum()) for k,v in flags.items()}
                        raise FloatingPointError(f'Invalid J2 history at {name}, chunk_start={i}, dtype={q.X.dtype}, counts={counts}, max_yield_excess_Pa={float((violation-tol).max())}')
                    parts.append(Prepared(q.X,q.T,q.dT,st.ep.detach(),st.kappa.detach(),dep.detach(),dk.detach(),(q.work+work).detach()))
            out[name]=Prepared(*(torch.cat([getattr(z,f.name) for z in parts]) for f in fields(Prepared)))
        return out

    @torch.enable_grad()
    def replay(self,model,xyz,states,thermal,device,dtype=torch.float32,chunk=8192):
        """Pathwise replay for a fixed model architecture and supplied history precision.
        For the complete clamped/released sequence use the solver-level replay, which switches architectures and retains the FP64 history convention.
        """
        outputs=[]
        for i in range(0,len(xyz),chunk):
            a=torch.as_tensor(xyz[i:i+chunk],device=device,dtype=dtype); X=a/self.lc
            ep=X.new_zeros((len(X),6)); k=X.new_zeros(len(X)); work=k.clone()
            for item in states:
                model.load_state_dict(item['model_state_dict']);model.eval()
                T=thermal.temperature(a,item['time_s']).reshape(-1)
                p=Prepared(X,T,torch.zeros_like(X),ep,k,X.new_zeros((len(X),6,3)),torch.zeros_like(X),work)
                _,u,s,e,st=self.mixed_field(model,p,graph=False)
                with torch.no_grad():
                    work=work+self.flow_work(p,st); ep=st.ep.detach(); k=st.kappa.detach()
            with torch.no_grad():
                K,G=self.material.elastic_moduli(T)
                tr=st.stress[:,:3].sum(1); dev=st.stress.clone();dev[:,:3]-=tr[:,None]/3
                elastic=tr.square()/(18*K)+dev.square().sum(1)/(4*G)
                row=dict(u_m=u*self.uc,temperature_K=T,stress_J2_Pa=st.stress,stress_pred_Pa=s*self.s0,
                         strain_kelvin=e,ep_kelvin=ep,kappa=k,delta_gamma=st.delta_gamma,
                         cumulative_flow_work_J_m3=work,elastic_energy_J_m3=elastic,
                         endpoint_flow_work_J_m3=self.material.flow_work(T,k),von_mises_Pa=von_mises(st.stress))
                outputs.append({key:v.detach().cpu() for key,v in row.items()})
        return {key:torch.cat([q[key] for q in outputs]).numpy() for key in outputs[0]}


## Hard auxiliary traction

class HardTractionMixedPhysics(MixedPhysics):
    def loss(self,model,data,masses,weights=None,*,training=True,packed=None,direct_j2_traction=True):
        """Traction uses only J2-returned stress.
        Predicted traction is already hard-constrained. Boundary constitutive consistency remains active for all six Kelvin components.
        """
        if not direct_j2_traction:
            raise ValueError('R10 requires direct J2 traction (no predicted/J2 blend).')
        w=DEFAULT_WEIGHTS if weights is None else weights
        (v,vs),(b,bs)=self.pack_training(data) if packed is None else packed
        X,_,s,_,sr=self.mixed_field(model,v,graph=training,stress_only=True)
        r=self.divergence(X,s,graph=training)
        c=s-sr/self.s0
        out={'eq':sum(masses[k]*self.ms(r[vs[k]]) for k in VOLS),
             'const':sum(masses[k]*self.ms(c[vs[k]]) for k in VOLS)}
        _,_,sb,_,rb=self.mixed_field(model,b,graph=training,stress_only=True)
        rb=rb/self.s0; cb=sb-rb
        for group,names in [('top',TOPS),('sides',SIDES)]:
            out[group]=sum(masses[k]*self.ms(self.traction(rb[bs[k]],k)) for k in names)
            out['bc_const_'+group]=sum(masses[k]*self.ms(cb[bs[k]]) for k in names)
        out['bc_const']=0.5*(out['bc_const_top']+out['bc_const_sides'])
        out['weighted']=sum(w[k]*out[k] for k in DEFAULT_WEIGHTS)
        return out


## Clamp release

class ReleasePhysics(HardTractionMixedPhysics):
    """Free-face objective plus prescribed bottom traction and consistency."""
    def pack_training(self,data):
        from mechanics_vanilla_datagen import VOLS
        return pack(data,VOLS),pack(data,(*TOPS,*SIDES,'bottom'))

    def loss(self,model,data,masses,weights=None,*,training=True,packed=None,direct_j2_traction=True,target=None):
        # Original free-face terms unchanged; one bottom group added with fixed weights.
        if target is None: raise ValueError('release requires frozen balanced bottom target')
        from mechanics_vanilla_datagen import VOLS
        w=DEFAULT_WEIGHTS if weights is None else weights
        (v,vs),(b,bs)=self.pack_training(data) if packed is None else packed
        X,_,s,_,sr=self.mixed_field(model,v,graph=training,stress_only=True)
        r=self.divergence(X,s,graph=training); c=s-sr/self.s0
        out={'eq':sum(masses[k]*self.ms(r[vs[k]]) for k in VOLS),
             'const':sum(masses[k]*self.ms(c[vs[k]]) for k in VOLS)}
        _,_,sb,_,rb=self.mixed_field(model,b,graph=training,stress_only=True)
        rb=rb/self.s0; cb=sb-rb
        for group,names in [('top',TOPS),('sides',SIDES)]:
            out[group]=sum(masses[k]*self.ms(self.traction(rb[bs[k]],k)) for k in names)
            out['bc_const_'+group]=sum(masses[k]*self.ms(cb[bs[k]]) for k in names)
        out['bc_const']=0.5*(out['bc_const_top']+out['bc_const_sides'])
        out['bottom']=self.ms(self.traction(rb[bs['bottom']],'bottom')-target/self.s0)
        out['bc_const_bottom']=self.ms(cb[bs['bottom']])
        out['weighted']=sum(w[k]*out[k] for k in DEFAULT_WEIGHTS)+w['top']*out['bottom']+w['bc_const']*out['bc_const_bottom']
        return out


## Balanced bottom reaction

def rigid_modes(x):
    x=np.asarray(x,dtype=np.float64); r=(x-np.array([DIMS[0]/2,DIMS[1]/2,0]))/max(DIMS)
    e=np.eye(3); return np.concatenate((np.broadcast_to(e,(len(x),3,3)),np.cross(e[None,:,:],r[:,None,:]).transpose(0,2,1)),axis=2)

def bottom_quadrature(nx,ny):
    a,wa=np.polynomial.legendre.leggauss(nx); b,wb=np.polynomial.legendre.leggauss(ny)
    xx,yy=np.meshgrid((a+1)*DIMS[0]/2,(b+1)*DIMS[1]/2,indexing='ij')
    x=np.column_stack((xx.ravel(),yy.ravel(),np.zeros(xx.size)))
    return x,(wa[:,None]*wb[None,:]).ravel()*DIMS[0]*DIMS[1]/4

def resultant(x,w,t):
    r=x-np.array([DIMS[0]/2,DIMS[1]/2,0]); return (w@t).tolist(),(w@np.cross(r,t)).tolist()

def project(x,w,t):
    R=rigid_modes(x); G=np.einsum('n,nij,nik->jk',w,R,R); b=np.einsum('n,nij,ni->j',w,R,t)
    a=np.linalg.solve(G,b); removed=R@a; balanced=t-removed
    norm=lambda q: float(np.sqrt(np.sum(w[:,None]*q*q)))
    F,M=resultant(x,w,t); Fb,Mb=resultant(x,w,balanced)
    diag=dict(raw_force_N=F,raw_moment_Nm=M,balanced_force_N=Fb,balanced_moment_Nm=Mb,
              correction_relative_L2=norm(removed)/max(norm(t),1e-30),removed_rms_Pa=norm(removed)/np.sqrt(w.sum()),condition_number=float(np.linalg.cond(G)))
    assert np.linalg.norm(Fb)<1e-10*max(1.,np.sum(w*np.linalg.norm(t,axis=1)))
    assert np.linalg.norm(Mb)<1e-10*max(1.,np.sum(w*np.linalg.norm(t,axis=1))*max(DIMS))
    return a,diag
