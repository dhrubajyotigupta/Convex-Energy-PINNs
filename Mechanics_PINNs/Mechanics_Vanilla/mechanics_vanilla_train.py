"""Incremental mixed strong-form mechanical PINN.

Full-batch Adam with independent monitoring and FP64 constitutive history.
Training advances through thermal loading, ambient closure and clamp release.
Only committed increments are used for restart. No FEM solution data enter training.
"""
import argparse, copy, csv, hashlib, json, os, random, shutil, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
from mechanics_vanilla_datagen import generate_banks, DIMS, VOLUME_M3, TOPS, SIDES
from mechanics_vanilla_model import HardTractionMixedPINN, ReleaseModel, ScaledRelease
from mechanics_vanilla_physics import (NoSyncMaterial, Prepared, j2_stress_only,
    HardTractionMixedPhysics, ReleasePhysics, bottom_quadrature, project, rigid_modes, resultant)
from mechanical_material import MechanicalMaterial
from thermal_loader import ThermalPINNLoader
from j2_torch import j2_return, kelvin_to_matrix

TIME_GRID = HERE.parent / 'Mechanics_Energy/best_run/time_grid_s.npy'
RELEASE_SCALE_UM = 1.5
RELEASE_LR = .0002

## Configuration and checkpoint utilities
WEIGHTS=dict(eq=1.,const=10.,bc_const=5.,top=1.,sides=1.)
MILESTONES=(4,40,80,240,380,381,391,401)
SCREEN=dict(eq_J2_rms_MPa_mm=10.,top_J2_rms_MPa=10.,max_side_J2_rms_MPa=10.,bottom_displacement_max_um=1e-5,
    eq_pred_rms_MPa_mm=10.,top_pred_rms_MPa=10.,max_side_pred_rms_MPa=10.,constit_rms_MPa=10.,bc_const_rms_MPa=10.)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def atomic_torch(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');torch.save(obj,tmp);os.replace(tmp,path)

def json_save(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)));os.replace(tmp,path)

def write_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r));tmp=Path(str(path)+'.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,keys,lineterminator='\n');writer.writeheader();writer.writerows(rows)
    os.replace(tmp,path)

def cpu_state(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
def flat(d):return {k:(v.item() if isinstance(v,np.generic) else v) for k,v in d.items() if isinstance(v,(bool,int,float,str,np.generic))}
def material_ok(d):return d['finite'] and d['constitutive_state_pass']

def cast_prepared(p, dtype):
    return Prepared(*(getattr(p,f).to(dtype=dtype) for f in Prepared.__dataclass_fields__))

def cast_bank(bank,dtype):
    return {f:cast_prepared(p,dtype) for f,p in bank.items()}


## Thermal history and incremental solver
class AmbientThermal:
    def temperature(self,x,t,with_grad=False):return x[:,0:1]*0+298. if with_grad else x.new_full((len(x),1),298.)
AMBIENT=AmbientThermal()

class Solver:
    def __init__(self,args,*,material=None,thermal=None,times=None,banks=None):
        self.args=args; self.root=Path(args.root).resolve(); self.out=Path(args.output).resolve()
        self.device=torch.device(args.device);self.dtype=torch.float32
        if self.device.type=='cuda':
            torch.cuda.set_device(self.device);torch.backends.cuda.matmul.allow_tf32=False
        random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
        self.cfg=dict(width=args.width,depth=args.depth,seed=args.seed,lc=1.5e-3,uc=1.5e-6,stress_scale=2e8,
            first_steps=args.first_steps,later_steps=args.later_steps,lr=args.lr,train_factor=args.train_factor,
            monitor_every=args.monitor_every,grad_clip=5.,weights=WEIGHTS,release_steps=20,precision='float32',history_precision='float64',history_field_evaluation='float64_from_frozen_float32_network',thermal_precision='float32')
        self.kw=dict(lc=self.cfg['lc'],uc=self.cfg['uc'],stress_scale=self.cfg['stress_scale'])
        self.clamped=self.make_clamped(); self.net=self.clamped
        self.material=material if material is not None else NoSyncMaterial(dtype=self.dtype).to(self.device)
        self.thermal=thermal if thermal is not None else ThermalPINNLoader(device=self.device)
        self.base_physics=HardTractionMixedPhysics(self.material,**self.kw);self.release_physics=ReleasePhysics(self.material,**self.kw)
        self.physics=self.base_physics
        # Read the original tables in double precision; do not promote rounded
        # single-precision material constants. Synthetic test
        # fixtures can supply their own material object.
        self.material64=(NoSyncMaterial(dtype=torch.float64).to(self.device)
                         if material is None else copy.deepcopy(material).to(self.device,dtype=torch.float64))
        self.physics64=HardTractionMixedPhysics(self.material64,**self.kw)
        if times is None:
            times=np.load(TIME_GRID,allow_pickle=False)
            assert len(times)==381 and np.all(np.diff(times)>0) and np.allclose(times[[0,1,4,40,80,240,380]],[0,.0125,.05,.5,1,3,12],rtol=0,atol=1e-9)
        self.times=np.asarray(times);self.nthermal=len(times)-1;self.closure=self.nthermal+1;self.end=self.closure+20
        self.banks,self.masses=generate_banks(args.seed,args.train_factor) if banks is None else banks
        self.history={};self.ledger=[];self.reaction=None;self.level=0;self.prior_wall_s=0.

    def make_clamped(self):return HardTractionMixedPINN(self.args.width,self.args.depth,**self.kw).to(self.device,dtype=self.dtype)
    def make_release(self,clamped):return ScaledRelease(clamped,self.args.width,self.args.depth,ratio=RELEASE_SCALE_UM*1e-6/self.cfg['uc'],**self.kw).to(self.device,dtype=self.dtype)
    def sync(self):
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)
    def phase(self,n):
        if n<=self.nthermal:return 'heating' if self.times[n]<=3.+1e-10 else 'cooling'
        return 'closure' if n==self.closure else 'release'
    def temp(self,n):return (self.thermal,float(self.times[n])) if n<=self.nthermal else (AMBIENT,float(self.times[-1]))
    def path(self,n):return self.out/'checkpoints'/f'level_{n:03d}.pt'
    def read(self,n):return torch.load(self.path(n),map_location='cpu',weights_only=True)
    def load_model(self,n,model=None):
        # Separate replay network; never overwrite active optimization model.
        c=self.read(n)
        if n<=self.closure:
            if model is None or isinstance(model,ReleaseModel):model=self.make_clamped()
        elif not isinstance(model,ReleaseModel):
            model=self.make_release(self.make_clamped())
        model.load_state_dict(c['model_state_dict']);model.eval();return model

    def prepare(self,n):
        therm,t=self.temp(n)
        return {k:self.physics.prepare(b,therm,t,self.device,self.dtype,history=self.history.get(k)) for k,b in self.banks.items()}

    def history_model(self, model):
        # Only used outside Adam. Never mutate the float32 training network.
        return copy.deepcopy(model).to(dtype=torch.float64).eval().requires_grad_(False)

    def commit_history(self, model, old):
        frozen=self.history_model(model)
        new={}
        for k,bank in old.items():
            try:
                updated=self.physics64.commit(frozen,cast_bank(bank,torch.float64),chunk=4096)
            except FloatingPointError:
                # Preserve the precise selected checkpoint and its previous
                # constitutive inputs if a genuine numerical failure remains.
                atomic_torch(self.out/f'failed_fp64_commit_level_{self.level+1:03d}.pt',
                    dict(level=self.level+1,bank=k,model_state_dict=cpu_state(model),
                         old={f:q.cpu() for f,q in bank.items()}))
                raise
            # Keep coordinates and temperature exactly as prepared by the
            # original float32 path. State and its gradients remain float64.
            new[k]={f:Prepared(q.X,q.T,q.dT,updated[f].ep,updated[f].kappa,
                          updated[f].dep,updated[f].dk,updated[f].work) for f,q in bank.items()}
        return new

    def targets(self,n):
        if n<=self.closure:return {k:None for k in self.banks}
        scale=1-(n-self.closure)/20
        return {k:scale*self.reaction['balanced'][k].to(self.device,dtype=self.dtype) for k in self.banks}

    def loss(self,p,packed,target,training):
        kwargs={} if target is None else {'target':target}
        return self.physics.loss(self.net,p,self.masses,WEIGHTS,training=training,packed=packed,direct_j2_traction=True,**kwargs)

    def diagnostics(self,p,target,*,precise=False,history=None):
        # Monitor loss and physical residuals use float32 evaluation.
        # Material admission is checked in double on any float32 failure;
        # final independent audits use double unconditionally.
        if precise:
            model=self.history_model(self.net); physics=self.physics64
            p=cast_bank(p,torch.float64)
        else:
            model=self.net;physics=self.physics
        d=physics.diagnostics(model,p,self.masses)
        # Stable CSV schema even when a monitor needs the precision fallback.
        d['audit_precision']='float64' if precise else 'float32'
        d['constitutive_state_pass_fp32']=d['constitutive_state_pass'] if not precise else None
        for key in ('min_delta_kappa','max_yield_violation_Pa','max_abs_trace_ep','min_flow_work_density'):
            d[key+'_fp32']=d[key] if not precise else 0.
        if not precise and d['finite'] and not d['constitutive_state_pass']:
            ref=self.physics64.diagnostics(self.history_model(model),cast_bank(history if history is not None else p,torch.float64),self.masses)
            d['constitutive_state_pass']=ref['finite'] and ref['constitutive_state_pass']
            for key in ('min_delta_kappa','max_yield_violation_Pa','max_abs_trace_ep','min_flow_work_density'):
                d[key]=ref[key]
            d['audit_precision']='float64_material_fallback'
        d['weak_normalized_rms']=d['weak_rms_work_J']/(self.cfg['stress_scale']*VOLUME_M3*self.cfg['uc']/self.cfg['lc'])
        d['net_vertical_force_N']=d['net_force_N'][2]
        if target is not None:
            _,_,_,_,st=physics.mixed_field(model,p['bottom'],graph=False)
            tr=physics.traction(st.stress,'bottom').detach()
            d['bottom_target_rms_MPa']=float((tr-target).square().mean().sqrt())/1e6
            # Clamped virtual fields vanish on bottom, hence still valid in release.
            with torch.no_grad():
                area=DIMS[0]*DIMS[1];err=(tr-target).double();x=p['bottom'].X.double()*self.cfg['lc']-err.new_tensor(DIMS)/2
                d['bottom_target_error_force_N']=(area*err.mean(0)).tolist()
                d['bottom_target_error_moment_Nm']=(area*torch.linalg.cross(x,err,dim=1).mean(0)).tolist()
        return d

    def screen(self,d,target):
        criteria={k:v for k,v in SCREEN.items() if target is None or k!='bottom_displacement_max_um'}
        return material_ok(d) and all(d[k]<=v for k,v in criteria.items()) and (target is None or d['bottom_target_rms_MPa']<=10.)

    ## Increment optimization and commitment
    def train_increment(self,n):
        t=self.temp(n)[1];self.sync();start=time.perf_counter();old=self.prepare(n);p={k:cast_bank(q,self.dtype) for k,q in old.items()};targets=self.targets(n)
        packed={k:self.physics.pack_training(p[k]) for k in ('train','monitor')};self.sync();prep_s=time.perf_counter()-start
        params=tuple(q for q in self.net.parameters() if q.requires_grad)
        budget=self.args.first_steps if n==1 else self.args.later_steps
        lr=self.args.lr if n==1 else self.args.lr*.2
        if n>self.closure:
            budget=self.args.release_updates
            lr=(RELEASE_LR/.2)*.2
        opt=torch.optim.Adam(params,lr=lr)
        sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=10,threshold=1e-3,min_lr=1e-5) if n==1 else None
        best=None;best_score=float('inf');best_epoch=-1;rows=[]
        self.sync();start=time.perf_counter()
        if self.device.type=='cuda':torch.cuda.reset_peak_memory_stats(self.device)
        def monitor(epoch):
            nonlocal best,best_score,best_epoch
            self.net.eval();d=self.diagnostics(p['monitor'],targets['monitor'],history=old['monitor'])
            vals={k:float(v.detach()) for k,v in self.loss(p['monitor'],packed['monitor'],targets['monitor'],False).items()}
            score=vals['weighted'];valid=material_ok(d) and all(np.isfinite(v) for v in vals.values())
            if valid and score<best_score:best=cpu_state(self.net);best_score=score;best_epoch=epoch
            old_lr=opt.param_groups[0]['lr']
            if epoch and sched is not None:sched.step(score if valid else float('inf'))
            row=dict(level=n,phase=self.phase(n),time_s=t,epoch=epoch,elapsed_s=time.perf_counter()-start,lr=old_lr,next_lr=opt.param_groups[0]['lr'],monitor_loss=score,monitor_screen=self.screen(d,targets['monitor']),**flat(d),**{f'loss_{k}':v for k,v in vals.items()})
            rows.append(row)
            # Append one row rather than repeatedly rewriting the entire monitor file.
            with (self.out/f'level_{n:03d}_monitor.csv').open('a',newline='') as f:
                w=csv.DictWriter(f,list(row),lineterminator='\n');
                if epoch==0:w.writeheader()
                w.writerow(row)
            print(f'level {n:03d} {self.phase(n):7s} t={t:.5f} | {epoch:5d}/{budget} | loss={score:.6g} | J2eq={d["eq_J2_rms_MPa_mm"]:.3f} | plastic={d["plastic_volume_pct"]:.3f}% | lr={opt.param_groups[0]["lr"]:.2g}',flush=True)
        (self.out/f'level_{n:03d}_monitor.csv').unlink(missing_ok=True)
        monitor(0)
        for epoch in range(1,budget+1):
            self.net.train();opt.zero_grad(set_to_none=True)
            loss=self.loss(p['train'],packed['train'],targets['train'],True)['weighted']
            loss.backward(inputs=params);gn=torch.nn.utils.clip_grad_norm_(params,5.)
            if not bool(torch.isfinite(loss.detach()) & torch.isfinite(gn)):
                raise FloatingPointError(f'Nonfinite loss/gradient level {n}, update {epoch}; no commit')
            opt.step()
            if epoch==1 or epoch%self.args.monitor_every==0 or epoch==budget:monitor(epoch)
        self.sync();opt_s=time.perf_counter()-start
        if best is None:raise RuntimeError(f'No admissible checkpoint at level {n}')
        self.net.load_state_dict(best);self.net.eval();start=time.perf_counter()
        audits={k:self.diagnostics(old[k],targets[k],precise=True) for k in ('validation_A','validation_B')}
        if not all(material_ok(d) for d in audits.values()):raise RuntimeError('Material audit failed; no commit')
        passed=all(self.screen(d,targets[k]) for k,d in audits.items());self.sync();audit_s=time.perf_counter()-start
        start=time.perf_counter();new=self.commit_history(self.net,old);self.sync();commit_s=time.perf_counter()-start
        self.one_step_check(old,new)
        report=dict(level=n,phase=self.phase(n),time_s=t,release_fraction=max(0,(n-self.closure)/20),best_epoch=best_epoch,updates_completed=budget,
            monitor_score=best_score,screen_pass=passed,material_pass=True,prepare_s=prep_s,optimization_s=opt_s,audit_s=audit_s,commit_s=commit_s,
            peak_cuda_allocated_MiB=torch.cuda.max_memory_allocated(self.device)/2**20 if self.device.type=='cuda' else 0.,
            **{f'{prefix}_{key}':v for prefix,k in [('A','validation_A'),('B','validation_B')] for key,v in flat(audits[k]).items()})
        json_save(self.out/f'level_{n:03d}_gate.json',dict(screen_pass=passed,banks=audits))
        ck=dict(level=n,time_s=t,phase=self.phase(n),model_state_dict=best,best_epoch=best_epoch,committed=True,screen_pass=passed)
        # Write checkpoint first; latest.pt is the authoritative atomic commit pointer.
        atomic_torch(self.path(n),ck)
        if n in self.milestones(): self.audit_replay(n,new)
        ledger=self.ledger+[report]
        atomic_torch(self.out/'latest.pt',dict(level=n,ledger=ledger,history={k:{f:v.cpu() for f,v in q.items()} for k,q in new.items()}))
        self.history=new;self.ledger=ledger;self.level=n
        write_csv(self.out/'increment_metrics.csv',ledger)
        print(f'COMMITTED {n:03d}/{self.end} | best={best_epoch} | physical screens={passed} | optimization={opt_s:.1f}s',flush=True)

    def milestones(self):return set(MILESTONES if self.nthermal==380 else (1,self.nthermal,self.closure,self.closure+1,self.end))

    def one_step_check(self,old,new):
        # Independent small batched J2 recomputation from PREVIOUS state.
        model=self.history_model(self.net)
        for k,q in old.items():
            samples=[];saved=[]
            for f,v in q.items():
                ix=torch.linspace(0,len(v.X)-1,min(8,len(v.X)),device=self.device).long()
                samples.append(v.take(ix));saved.append(new[k][f].take(ix))
            cat=lambda seq,attr:torch.cat([getattr(v,attr) for v in seq])
            p=cast_prepared(Prepared(*(cat(samples,f) for f in Prepared.__dataclass_fields__)),torch.float64)
            _,_,_,_,st=self.physics64.mixed_field(model,p,graph=False)
            for a,b,rtol,atol in [(st.ep,cat(saved,'ep'),2e-4,1e-7),(st.kappa,cat(saved,'kappa'),2e-4,1e-7),(p.work+self.physics64.flow_work(p,st),cat(saved,'work'),2e-3,20.)]:
                torch.testing.assert_close(a.detach(),b,rtol=rtol,atol=atol)

    ## Chronological history replay
    def replay(self,xyz,n,chunk=8192):
        # Step outermost: load each network once for the entire requested bank.
        x=torch.as_tensor(xyz,device=self.device,dtype=self.dtype);X32=x/self.cfg['lc'];X=X32.double();ep=X.new_zeros((len(x),6));k=X.new_zeros(len(x));work=k.clone();model=None
        for i in range(1,n+1):
            model=self.load_model(i,model).to(dtype=torch.float64).requires_grad_(False);therm,t=self.temp(i);T=therm.temperature(X32*self.cfg['lc'],t).reshape(-1).double()
            out=[]
            for a in range(0,len(x),chunk):
                sl=slice(a,a+chunk);xx=X[sl];kk=k[sl]
                p=Prepared(xx,T[sl],torch.zeros_like(xx),ep[sl],kk,xx.new_zeros((len(xx),6,3)),torch.zeros_like(xx),work[sl])
                _,u,s,e,st=self.physics64.mixed_field(model,p,graph=False)
                with torch.no_grad():
                    ww=p.work+self.physics64.flow_work(p,st);ep[sl]=st.ep;k[sl]=st.kappa;work[sl]=ww
                    if i==n:out.append(dict(u_m=(u*self.cfg['uc']).detach().cpu(),stress_J2_Pa=st.stress.detach().cpu(),stress_pred_Pa=(s*self.cfg['stress_scale']).detach().cpu(),ep_kelvin=st.ep.detach().cpu(),kappa=st.kappa.detach().cpu(),temperature_K=T[sl].detach().cpu(),cumulative_flow_work_J_m3=ww.detach().cpu()))
        return {key:torch.cat([z[key] for z in out]).numpy() for key in out[0]}

    def audit_replay(self,n,new):
        xs=[];refs=[]
        for k,bank in self.banks.items():
            for f,x in bank.items():
                ix=np.linspace(0,len(x)-1,min(8,len(x)),dtype=int);xs.append(x[ix]);refs.append(new[k][f].take(torch.as_tensor(ix,device=self.device)))
        v=self.replay(np.concatenate(xs),n)
        for key,attr,atol,rtol in [('ep_kelvin','ep',1e-7,2e-4),('kappa','kappa',1e-7,2e-4),('cumulative_flow_work_J_m3','work',20.,2e-3)]:
            ref=torch.cat([getattr(p,attr) for p in refs]).cpu().numpy();np.testing.assert_allclose(v[key],ref,atol=atol,rtol=rtol)
        print(f'PASS: independent full history replay at {n}',flush=True)

    ## Clamp release
    def build_reaction(self):
        # True pathwise returned stress at closure, using deterministic quadrature.
        x,w=bottom_quadrature(41,21);x2,w2=bottom_quadrature(61,31)
        names=list(self.banks);parts=[x,x2]+[self.banks[k]['bottom'] for k in names]
        vals=self.replay(np.concatenate(parts),self.closure)['stress_J2_Pa'];v=torch.from_numpy(vals).double()
        tr=self.base_physics.traction(v,'bottom').numpy();split=np.split(tr,np.cumsum([len(p) for p in parts])[:-1])
        a,d=project(x,w,split[0]);b2=split[1]-rigid_modes(x2)@a
        F,M=resultant(x2,w2,b2);den=float(w2@np.linalg.norm(split[1],axis=1));d.update(independent_force_N=F,independent_moment_Nm=M,independent_force_fraction=float(np.linalg.norm(F)/max(den,1e-12)),independent_moment_fraction=float(np.linalg.norm(M)/max(den*max(DIMS),1e-12)))
        json_save(self.out/'reaction_projection.json',d)
        if max(d['independent_force_fraction'],d['independent_moment_fraction'])>.01:
            raise RuntimeError('Reaction projection quadrature not independently balanced within 1%; inspect reaction_projection.json')
        self.reaction=dict(coefficients=torch.from_numpy(a),balanced={k:torch.from_numpy(t-rigid_modes(self.banks[k]['bottom'])@a) for k,t in zip(names,split[2:])},raw={k:torch.from_numpy(t.copy()) for k,t in zip(names,split[2:])})
        atomic_torch(self.out/'reaction.pt',self.reaction)
        self.start_release()

    def check_history(self):
        for k,b in self.banks.items():
            for f,x in b.items():
                p=self.history[k][f]
                torch.testing.assert_close(p.X,torch.as_tensor(x,device=self.device,dtype=self.dtype)/self.cfg['lc'],rtol=0,atol=0)
                for field in ('ep','kappa','dep','dk','work'):
                    a=getattr(p,field)
                    assert a.dtype==torch.float64 and bool(torch.isfinite(a).all()), (k,f,field)

    def start_release(self):
        self.clamped=self.load_model(self.closure)
        devices=[self.device.index if self.device.index is not None else torch.cuda.current_device()] if self.device.type=='cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.args.seed+50000);self.net=self.make_release(self.clamped)
        self.physics=self.release_physics
        self.net.eval();p=self.physics.prepare(self.banks['monitor'],AMBIENT,self.times[-1],self.device,self.dtype,history=self.history['monitor'])
        stage0={}
        release64=self.history_model(self.net);clamped64=self.history_model(self.clamped)
        for f,q in cast_bank(p,torch.float64).items():
            _,u,s,e,st=self.physics64.mixed_field(release64,q,graph=False)
            _,uc,sc,ec,stc=self.physics64.mixed_field(clamped64,q,graph=False)
            for a,b,atol in [(u,uc,1e-7),(s,sc,1e-7),(e,ec,1e-9),(st.stress,stc.stress,200.)]:torch.testing.assert_close(a,b,atol=atol,rtol=1e-6)
            stage0[f]=dict(displacement_difference_um=float((u-uc).detach().abs().max())*self.cfg['uc']*1e6,returned_stress_difference_Pa=float((st.stress-stc.stress).detach().abs().max()),aux_stress_difference_Pa=float((s-sc).detach().abs().max())*self.cfg['stress_scale'],max_kappa_change=float((st.kappa-q.kappa).detach().abs().max()))
            torch.testing.assert_close(st.ep,q.ep,atol=1e-7,rtol=2e-4);torch.testing.assert_close(st.kappa,q.kappa,atol=1e-7,rtol=2e-4)
            if f=='bottom':
                raw=self.reaction['raw']['monitor'].to(self.device,dtype=torch.float64);balanced=self.reaction['balanced']['monitor'].to(self.device,dtype=torch.float64)
                ret=self.physics.traction(st.stress,'bottom');torch.testing.assert_close(ret-balanced,raw-balanced,atol=2e4,rtol=3e-5)
                stage0[f]['additional_traction_mismatch_error_Pa']=float((ret-raw).detach().abs().max())
                stage0[f]['removed_traction_rms_Pa']=float((raw-balanced).square().mean().sqrt())
        json_save(self.out/'release_stage0.json',stage0)
        print('PASS: release stage-0 identity, unchanged history and removed bottom reaction',flush=True)

    ## Run initialization and restart
    def manifest(self):
        # Hash inputs once; restart refuses incompatible data or source.
        files=list(HERE.glob('*.py'))+list((self.root/'FEM_Mechanics'/'material').glob('*.py'))+list((self.root/'FEM_Mechanics'/'material').glob('*.csv'))
        files+=list(HERE.parent.glob('*.py'))
        if TIME_GRID.is_file():files.append(TIME_GRID)
        if (self.root/'FEM_Mechanics'/'j2_plasticity.py').exists():files.append(self.root/'FEM_Mechanics'/'j2_plasticity.py')
        if hasattr(self.thermal,'checkpoints'):files+=list(self.thermal.checkpoints.glob('step_*.pt'))+[self.thermal.model_source]
        return dict(config=self.cfg,release_config=dict(corrector_scale_um=RELEASE_SCALE_UM,updates_per_stage=self.args.release_updates,lr=RELEASE_LR,stages=20),times=self.times.tolist(),source_and_inputs={str(p):sha(p) for p in sorted(files)},torch_version=str(torch.__version__))

    def initialize(self,resume=False):
        manifest=self.manifest()
        if resume:
            old=json.loads((self.out/'manifest.json').read_text());assert old==manifest,'Resume config/source/input mismatch'
            c=torch.load(self.out/'latest.pt',map_location='cpu',weights_only=True);self.level=int(c['level']);self.ledger=c['ledger']
            if (self.out/'summary.json').exists():self.prior_wall_s=float(json.loads((self.out/'summary.json').read_text()).get('recorded_wall_s',0.))
            self.history={k:{f:Prepared.from_cpu(v,self.device) for f,v in q.items()} for k,q in c['history'].items()}
            for k,b in self.banks.items():
                for f,x in b.items():torch.testing.assert_close(self.history[k][f].X,torch.as_tensor(x,device=self.device,dtype=self.dtype)/self.cfg['lc'],rtol=0,atol=0)
            self.net=self.load_model(self.level);self.physics=self.release_physics if self.level>self.closure else self.base_physics
            if self.level>=self.closure and (self.out/'reaction.pt').exists():self.reaction=torch.load(self.out/'reaction.pt',map_location='cpu',weights_only=True)
            if self.level>self.closure and self.reaction is None:
                raise FileNotFoundError('Missing frozen bottom reaction for release restart')
            self.check_history()
            self.audit_replay(self.level,self.history);write_csv(self.out/'increment_metrics.csv',self.ledger)
            print(f'Resumed committed level {self.level}',flush=True)
        else:
            self.out.mkdir(parents=True,exist_ok=False);(self.out/'checkpoints').mkdir();(self.out/'source_snapshot').mkdir()
            for p in HERE.glob('*.py'):shutil.copy2(p,self.out/'source_snapshot'/p.name)
            json_save(self.out/'manifest.json',manifest)
            np.savez_compressed(self.out/'anchors.npz',**{f'{k}__{f}':x for k,b in self.banks.items() for f,x in b.items()})

    def run(self):
        start=time.perf_counter();limit=self.end if self.args.stop_after is None else min(self.end,self.args.stop_after)
        if self.level>=self.closure and self.level<self.end:
            if self.reaction is None:self.build_reaction()
            elif self.level==self.closure:self.start_release()
        for n in range(self.level+1,limit+1):
            self.train_increment(n)
            if n==self.closure:
                self.check_history()
                self.build_reaction()
            self.save_summary(start, False)
        if self.level==self.end:
            self.check_history()
            self.final_probe_audit()
            self.save_summary(start, True)

    def save_summary(self,start,final_audit):
        passed=all(r['screen_pass'] for r in self.ledger)
        json_save(self.out/'summary.json',dict(last_committed=self.level,complete=self.level==self.end and final_audit,
            final_probe_replay_pass=final_audit,all_screens_pass=passed,
            status='SCREEN-PASS PATH' if passed else 'EXPLORATORY PATH - NOT CONVERGED',
            optimization_s=sum(r['optimization_s'] for r in self.ledger),
            updates_completed=sum(r['updates_completed'] for r in self.ledger),
            session_wall_s=time.perf_counter()-start,recorded_wall_s=self.prior_wall_s+time.perf_counter()-start))

    def final_probe_audit(self):
        # Reconstruct the closure once, advance the released history and compare
        # with an independent replay of the entire chronological checkpoint path.
        xyz,_=probe_grid()
        fields=self.replay(xyz,self.closure)
        for n in range(self.closure+1,self.end+1):
            fields=advance_probe(self,xyz,fields,n)
        exact=self.replay(xyz,self.end)
        for key,atol,rtol in [('ep_kelvin',1e-7,2e-4),('kappa',1e-7,2e-4),('cumulative_flow_work_J_m3',20.,2e-3)]:
            np.testing.assert_allclose(fields[key],exact[key],atol=atol,rtol=rtol)
        print('PASS: final independent probe replay',flush=True)


## Independent probe grid and history update
def quadrature(axes,orders,fixed=None):
    nodes=[];weights=[]
    for ax,o in zip(axes,orders):
        z,w=np.polynomial.legendre.leggauss(o);nodes.append((z+1)*DIMS[ax]/2);weights.append(w*DIMS[ax]/2)
    meshes=np.meshgrid(*nodes,indexing='ij');wm=np.meshgrid(*weights,indexing='ij')
    xyz=np.zeros((meshes[0].size,3));w=np.prod(wm,axis=0).ravel()
    for ax,m in zip(axes,meshes):xyz[:,ax]=m.ravel()
    if fixed is not None:xyz[:,fixed[0]]=fixed[1]
    return xyz,w


def probe_grid():
    parts=[];spec=[];pos=0
    def add(kind,axis,coord,xyz,w,sign=1):
        nonlocal pos
        spec.append(dict(kind=kind,axis=axis,coord=coord,start=pos,stop=pos+len(xyz),w=w,sign=sign));parts.append(xyz);pos+=len(xyz)
    for ax in (0,1):
        axes=[i for i in range(3) if i!=ax]
        for coord in np.linspace(0,DIMS[ax],22)[1:-1]:
            x,w=quadrature(axes,(24,16),(ax,coord));add('section',ax,coord,x,w)
    x,w=quadrature([0,1,2],(32,12,12));add('volume',-1,0.,x,w)
    for ax in range(3):
        axes=[i for i in range(3) if i!=ax]
        for sign in (-1,1):
            c=0. if sign<0 else DIMS[ax];x,w=quadrature(axes,(24,16),(ax,c));add('face',ax,c,x,w,sign)
    return np.concatenate(parts),spec


def advance_probe(s,xyz,old,n):
    # Unseen deterministic quadrature: carry only the pointwise FP64 state, not training or gradients. Same frozen network and return mapping as replay.
    model=s.history_model(s.load_model(n));x=torch.as_tensor(xyz,device=s.device,dtype=s.dtype);X=(x/s.cfg['lc']).double();out=[]
    for start in range(0,len(x),8192):
        sl=slice(start,start+8192);xx=X[sl];N=len(xx)
        ep=torch.as_tensor(old['ep_kelvin'][sl],device=s.device,dtype=torch.float64);k=torch.as_tensor(old['kappa'][sl],device=s.device,dtype=torch.float64)
        work=torch.as_tensor(old['cumulative_flow_work_J_m3'][sl],device=s.device,dtype=torch.float64)
        p=Prepared(xx,xx.new_full((N,),298.),torch.zeros_like(xx),ep,k,xx.new_zeros((N,6,3)),torch.zeros_like(xx),work)
        _,u,ss,_,st=s.physics64.mixed_field(model,p,graph=False)
        ww=work+s.physics64.flow_work(p,st)
        out.append({key:v.detach().cpu().numpy() for key,v in dict(u_m=u*s.cfg['uc'],stress_J2_Pa=st.stress,stress_pred_Pa=ss*s.cfg['stress_scale'],ep_kelvin=st.ep,kappa=st.kappa,temperature_K=p.T,cumulative_flow_work_J_m3=ww).items()})
    return {k:np.concatenate([v[k] for v in out]) for k in out[0]}


## Numerical preflight
def preflight(solver):
    ROOT=solver.root; DEVICE=solver.device; DTYPE=solver.dtype; TIMES=solver.times; banks=solver.banks; masses=solver.masses; net=solver.net; thermal=solver.thermal; physics=solver.base_physics; Physics=type(physics)
    CFG=dict(solver.cfg,hard_stress_bc=True,direct_j2_traction=True)
    fem_code=ROOT/'FEM_Mechanics'; saved_path=sys.path.copy()
    try:
        sys.path.insert(0,str(fem_code))
        from material.ss316l_properties import SS316LProperties
        from j2_plasticity import j2_update
    finally:
        sys.path[:]=saved_path
    fem_mat=SS316LProperties()
    checks=[]; rng=np.random.default_rng(198)
    N=64
    for dtype in (torch.float64, DTYPE):
        tm=MechanicalMaterial(dtype=dtype).to(DEVICE)
        ep0=np.zeros((N,6)); k0=np.zeros(N)
        ep_t=torch.zeros((N,6),device=DEVICE,dtype=dtype); k_t=ep_t[:,0].clone()
        worst=[0.,0.,0.,0.]
        for j in range(8):
            T=np.linspace(298,1800,N) if j%2 else np.full(N,298.+100*j)
            # Includes elastic states, hydrostatic and free expansion, nonproportional plastic loading,
            # unloading and strain beyond the last hardening knot. The latter is a material-point test only.
            eps=rng.normal(size=(N,6))*[1e-5,.005,.02,.06,.001,.25,.01,.002][j]
            eps[0]=0; eps[1]=float(fem_mat.thermal_strain(T[1]))*np.array([1,1,1,0,0,0]);eps[2]=[.002,.002,.002,0,0,0]
            ref=j2_update(eps,T,ep0,k0,fem_mat,compute_tangent=False,compute_energy=True)
            tt=torch.as_tensor(T,device=DEVICE,dtype=dtype); ee=torch.as_tensor(eps,device=DEVICE,dtype=dtype)
            with torch.no_grad():
                st=j2_return(ee,tt,ep_t,k_t,tm); ww=tm.plastic_work_increment(tt,k_t,st.delta_gamma)
            a=st.stress.cpu().numpy(); b=st.ep.cpu().numpy(); c=st.kappa.cpu().numpy(); w=ww.cpu().numpy()
            diffs=[np.max(abs(a-ref.stress)),np.max(abs(b-ref.plastic_strain)),np.max(abs(c-ref.kappa)),np.max(abs(w-ref.plastic_work))]
            worst=np.maximum(worst,diffs)
            # Absolute+relative tolerances account for single-precision cancellation in plastic return.
            if dtype==torch.float64: sa, sr, ea, er, wa, wr=1e-2,1e-10,1e-11,1e-9,1e-3,1e-9
            else: sa,sr,ea,er,wa,wr=2e4,3e-5,3e-6,3e-5,1e3,3e-5
            np.testing.assert_allclose(a,ref.stress,atol=sa,rtol=sr)
            np.testing.assert_allclose(b,ref.plastic_strain,atol=ea,rtol=er)
            np.testing.assert_allclose(c,ref.kappa,atol=ea,rtol=er)
            np.testing.assert_allclose(w,ref.plastic_work,atol=wa,rtol=wr)
            assert torch.all(st.kappa>=k_t) and torch.all(ww>=0)
            ep0=ref.plastic_strain; k0=ref.kappa; ep_t=st.ep; k_t=st.kappa
        checks.append(dict(dtype=str(dtype),max_stress_error_Pa=float(worst[0]),max_ep_error=float(worst[1]),max_kappa_error=float(worst[2]),max_flow_work_density_error=float(worst[3])))
    # Analytic Kelvin divergence, using dimensionless coordinates.
    X=torch.rand((11,3),device=DEVICE,dtype=DTYPE,requires_grad=True); x,y,z=X.unbind(1)
    s=torch.stack((x,2*y,3*z,torch.sqrt(X.new_tensor(2.))*y,torch.sqrt(X.new_tensor(2.))*z,torch.sqrt(X.new_tensor(2.))*x),dim=1)
    expected=X.new_tensor([2.,3.,4.]).expand_as(X)
    torch.testing.assert_close(physics.divergence(X,s,graph=False),expected)
    # Hard clamp and zero-state material / gradient check on true geometry.
    X0=torch.as_tensor(banks['train']['bottom'],device=DEVICE,dtype=DTYPE)/CFG['lc']
    assert torch.count_nonzero(net.u_m(X0))==0
    # Returned-stress divergence: central FD with nonzero old history and thermal gradients.
    # Same local history lifting as the independent monitor; check away from yield switches.

    p64=Physics(MechanicalMaterial(dtype=torch.float64).to(DEVICE),CFG['lc'],CFG['uc'],CFG['stress_scale'])
    m64=copy.deepcopy(net).to(dtype=torch.float64)
    with torch.no_grad():
        gen=torch.Generator(device=DEVICE).manual_seed(241)
        m64.net[-1].weight.normal_(0.,.001,generator=gen)
    Xc=torch.tensor([[5.,2.,1.],[12.,3.,1.5]],device=DEVICE,dtype=torch.float64)
    def analytic_history(X):
        T=610.+2.*X[:,0]+3.*X[:,2]; dt=X.new_tensor([2.,0.,3.]).expand_as(X)
        amp=1e-4+1e-5*X[:,0]; ep=amp[:,None]*X.new_tensor([1.,-1.,0.,0.,0.,0.])
        dep=X.new_zeros((len(X),6,3));dep[:,0,0]=1e-5;dep[:,1,0]=-1e-5
        k=.003+2e-5*X[:,2];dk=X.new_tensor([0.,0.,2e-5]).expand_as(X)
        return Prepared(X,T,dt,ep,k,dep,dk,torch.zeros_like(k))
    Xp,_,_,st0=p64.field(m64,analytic_history(Xc),graph=True,lift=True)
    exact=p64.divergence(Xp,st0.stress/p64.s0,graph=False)
    fd=torch.zeros_like(exact);h=1e-4
    from j2_torch import kelvin_to_matrix
    for j in range(3):
        d=torch.zeros_like(Xc);d[:,j]=h
        sm=[]
        for q in (Xc+d,Xc-d):
            _,_,_,st=p64.field(m64,analytic_history(q),graph=False)
            sm.append(kelvin_to_matrix(st.stress/p64.s0)[:,:,j].detach())
        fd+=(sm[0]-sm[1])/(2*h)
    torch.testing.assert_close(exact,fd,rtol=2e-3,atol=2e-5)
    checks.append(dict(check='returned_divergence_FD',max_abs_error=float((exact-fd).abs().max())))
    for k in checks:print(k)
    print('PASS: FEM/Torch J2 path parity, analytic Kelvin divergence, exact clamp, returned-stress FD')


    # Hard traction: use a deliberately nonzero auxiliary field, not the trivial initial zero head.
    if CFG['hard_stress_bc']:
        for dtype in (torch.float64, DTYPE):
            test_model=copy.deepcopy(net).to(dtype=dtype)
            # Recover exact geometry in each test dtype (casting float32 buffers to
            # float64 does not restore their original precision).
            test_model.dims_star.copy_(torch.as_tensor(DIMS / CFG['lc'],device=DEVICE,dtype=dtype))
            with torch.no_grad():
                gen=torch.Generator(device=DEVICE).manual_seed(713)
                test_model.net[-1].weight.normal_(0.,.01,generator=gen)
                test_model.net[-1].bias.copy_(torch.linspace(.1,.9,9,device=DEVICE,dtype=dtype))
            tol=1e-12 if dtype==torch.float64 else 2e-6
            max_free=0.
            for face in (*TOPS,*SIDES):
                x=torch.as_tensor(banks['monitor'][face],device=DEVICE,dtype=dtype)/CFG['lc']
                with torch.no_grad():
                    s=test_model(x)[1]; tr=physics.traction(s,face)
                    max_free=max(max_free,float(tr.abs().max()))
                    assert float(tr.abs().max())<=tol, f'Hard traction failed: {face}'
            # Nonzero admissible reaction at bottom center; displacement remains exactly clamped.
            x=test_model.dims_star.to(dtype=dtype,device=DEVICE)[None,:]*torch.tensor([[.5,.5,0.]],device=DEVICE,dtype=dtype)
            with torch.no_grad():
                u,s=test_model(x)
                assert torch.count_nonzero(u)==0
                assert float(physics.traction(s,'bottom').abs().max())>1e-3
            # The auxiliary divergence must differentiate the distance factors as well.
            x=(test_model.dims_star.to(dtype=dtype,device=DEVICE)[None,:]*torch.tensor([[.25,.4,.6],[.75,.7,.2]],device=DEVICE,dtype=dtype)).requires_grad_(True)
            d=physics.divergence(x,test_model(x)[1],graph=False)
            fd=torch.zeros_like(d); h=1e-4 if dtype==torch.float64 else 1e-2
            for j in range(3):
                dx=torch.zeros_like(x); dx[:,j]=h
                with torch.no_grad():
                    fd+=(kelvin_to_matrix(test_model(x+dx)[1])[:,:,j]-kelvin_to_matrix(test_model(x-dx)[1])[:,:,j])/(2*h)
            torch.testing.assert_close(d,fd,rtol=2e-3,atol=1e-5 if dtype==torch.float64 else 2e-5)
            checks.append(dict(check='hard_auxiliary_traction',dtype=str(dtype),max_dimensionless_free_traction=max_free,max_divergence_FD_error=float((d-fd).abs().max())))
        print('PASS: hard auxiliary traction on all five free faces, nonzero bottom reaction permitted, auxiliary divergence FD')
        del test_model,x,s,tr,u,d,fd,dx

    # Compare the exact stress-only fast path and full shared return, including gradients.
    for dtype in (torch.float64, DTYPE):
        refmat=MechanicalMaterial(dtype=dtype).to(DEVICE)
        optmat=NoSyncMaterial(dtype=dtype).to(DEVICE)
        temp=torch.linspace(298.,1800.,64,device=DEVICE,dtype=dtype).requires_grad_(True)
        gen=torch.Generator(device=DEVICE).manual_seed(123)
        ep=torch.zeros((64,6),device=DEVICE,dtype=dtype);ep[:,0]=1e-4;ep[:,1]=-1e-4
        k=torch.linspace(.001,.12,64,device=DEVICE,dtype=dtype)
        identity=ep.new_tensor([1.,1.,1.,0.,0.,0.])
        strain=(ep+refmat.thermal_strain(temp.detach())[:,None]*identity).detach()
        strain[32:]+=torch.randn((32,6),device=DEVICE,dtype=dtype,generator=gen)*.02
        strain.requires_grad_(True)
        returned=j2_return(strain,temp,ep,k,refmat)
        assert bool(returned.plastic.any()) and bool((~returned.plastic).any())
        sr=returned.stress
        sf=j2_stress_only(strain,temp,ep,k,optmat)
        torch.testing.assert_close(sr,sf,rtol=0,atol=0)
        gr=torch.autograd.grad((sr/CFG['stress_scale']).square().mean(),(strain,temp))
        gf=torch.autograd.grad((sf/CFG['stress_scale']).square().mean(),(strain,temp))
        for a,b in zip(gr,gf):torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7)
    print('PASS: optimized J2 stress and gradients')
    # A small actual thermal bank tests the full training graph before training.
    small={k:a[:min(12,len(a))] for k,a in banks['train'].items()}
    p=physics.prepare(small,thermal,TIMES[1],DEVICE,DTYPE)
    loss=physics.loss(net,p,masses,CFG['weights'],direct_j2_traction=CFG['direct_j2_traction'])['weighted']
    grad=torch.autograd.grad(loss,tuple(net.parameters()))
    assert all(bool(torch.isfinite(g).all()) for g in grad)
    print('PASS: finite loss and parameter gradients')
    del small,p,loss,grad,refmat,optmat,m64,p64
    release_checks(solver)

def release_checks(s):
    frozen=copy.deepcopy(s.clamped);model=s.make_release(frozen)
    X=model.dims_star.new_tensor([[.3,.4,.5],[.7,.6,.2]])*model.dims_star
    for a,b in zip(model(X),frozen(X)):torch.testing.assert_close(a,b)
    with torch.no_grad():
        gen=torch.Generator(device=s.device).manual_seed(72)
        model.net[-1].weight.normal_(0,.03,generator=gen)
        model.net[-1].bias.fill_(.05)
    u,_=model(model.gauge);torch.testing.assert_close(torch.cat((u[0],u[1,1:],u[2,2:])),torch.zeros(6,device=s.device),atol=1e-6,rtol=0)
    for f in (*TOPS,*SIDES):
        x=torch.as_tensor(s.banks['monitor'][f],device=s.device,dtype=s.dtype)/s.cfg['lc'];tr=s.base_physics.traction(model(x)[1],f)
        assert float(tr.detach().abs().max())<2e-6
    x,w=bottom_quadrature(11,9); R=rigid_modes(x); a=np.arange(1.,7.)*1e6
    # Known incompatible traction + quadratic with exactly zero mean and moments.
    t=R@a; t[:,2]+=1e6*((x[:,0]/DIMS[0]-.5)**2-1/12)
    recovered,d=project(x,w,t);np.testing.assert_allclose(recovered,a,rtol=1e-10,atol=1e-6)
    print('PASS: release 3-2-1 gauge, five hard free faces, zero corrector, six-mode reaction projection',flush=True)


## Training entry point
def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--seed',type=int,default=6)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--stop-after',type=int,choices=range(1,402),metavar='LEVEL')
    p.add_argument('--preflight-only',action='store_true')
    a=p.parse_args()
    a.root=ROOT
    a.output=ROOT/'_local_runs'/'mechanics_vanilla'/f'seed_{a.seed}'
    # Define model architecture here
    a.width=32; a.depth=5; a.lr=.001
    a.first_steps=10000; a.later_steps=2000; a.release_updates=7000
    a.train_factor=8; a.monitor_every=100
    return a


if __name__=='__main__':
    args=cli()
    torch.set_num_threads(1)
    s=Solver(args)
    preflight(s)
    if not args.preflight_only:
        s.initialize(args.resume)
        s.run()
