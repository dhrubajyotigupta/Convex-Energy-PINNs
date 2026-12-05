"""Train the Mechanical Energy PINN with the selected training settings."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BEST_RUN = HERE / 'best_run'
LOCAL_RUNS = ROOT / '_local_runs' / 'mechanics_energy'
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from mechanics_energy_model import MechanicsEnergyPINN, ReleaseCorrectionPINN
from mechanics_energy_datagen import (generate_points, uniform_volume, DIMS, VOLUME_M3,
    VOLS, FACES, NORMALS, DEFAULT_COUNTS, MONITOR_COUNTS, HOT_HI, HOT_LO)
from mechanics_energy_physics import (
    EnergyPhysics, PreparedVolume, check_energy_stress_consistency,
    bottom_gauss, freeze_clamped_reaction, weak_release_potential,
    weak_release_independent_tests, lambda_one_stationarity,
    weak_reaction_extension_audit, independent_weak_work_tests,
    verify_incremental_energy_with_nonzero_history)
from mechanical_material import MechanicalMaterial
from thermal_loader import ThermalPINNLoader

## Production settings
DEFAULTS=dict(device='cuda:0',seed=4,eval_seed=172903,use_scheduler=True,width=48,layers=5,lc=.0015,uc=1e-4,
    first_adam_steps=2000,later_adam_steps=350,closing_adam_steps=1200,
    release_adam_steps=1200,first_time_cap_s=240.,later_time_cap_s=90.,
    closing_time_cap_s=240.,release_time_cap_s=180.,learning_rate_first=1.e-3,
    learning_rate_later=2.e-4,learning_rate_release=3.e-4,
    minimum_lr=1.e-5,monitor_every=25,minimum_first_steps=500,
    minimum_later_steps=80,plateau_checks=3,early_stop_checks=12,
    grad_clip=5.,gate_every=20,probe_equilibrium=False,
    monitor_points=1000,gate_points=1500,release_bottom_nx=21,
    release_bottom_ny=11,release_stages=20,
    monitor_abs_tolerance_J=1.e-10,lambda_one_tolerance=5.e-4,
    reaction_extension_warn_relative=.2,
    volume_counts=dict(vol_outside=9600,vol_hot=12800,vol_mid=6400),
    validation_counts=dict(vol_outside=4000,vol_hot=5333,vol_mid=2667),
    run_name='seed_4',
    results_root=None,thermal_best_run=None,
    allow_unverified_history=True,force_balance_warn_fraction=.05,
    time_grid=None)

## File utilities

def atomic_torch(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    torch.save(payload,temp);os.replace(temp,path)


def json_safe(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,torch.Tensor):return x.detach().cpu().tolist()
    if isinstance(x,Path):return str(x)
    raise TypeError(type(x).__name__)


def atomic_json(path,payload):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(payload,indent=2,default=json_safe))
    os.replace(temp,p)


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_npz(path,**arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f,**arrays)
    os.replace(tmp,path)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


## Time grid and frozen thermal model

def load_time_grid(path):
    """Read the exact archived 381-node mechanical time schedule."""
    times = np.load(path, allow_pickle=False)
    if (times.shape != (381,) or not np.isfinite(times).all()
            or not np.all(np.diff(times) > 0)
            or abs(times[0]) > 1e-10 or abs(times[240] - 3) > 1e-9
            or abs(times[-1] - 12) > 1e-9):
        raise ValueError('Invalid mechanical time grid')
    return times.astype(np.float64, copy=False)


def default_device():
    return 'cuda:0' if torch.cuda.is_available() else 'cpu'


def make_thermal_loader(best_run=None, device='cpu'):
    """Reproduce the production seed-42 constructor without changing mechanics RNG."""
    device = torch.device(device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    np_state, py_state = np.random.get_state(), random.getstate()
    try:
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(42)
            for idx in devices:
                with torch.cuda.device(idx):
                    torch.cuda.manual_seed(42)
            np.random.seed(42)
            random.seed(42)
            return ThermalPINNLoader(best_run=best_run, device=device)
    finally:
        np.random.set_state(np_state)
        random.setstate(py_state)


def thermal_identity(loader):
    # Hash actual model inputs, not absolute paths or uninitialized networks.
    paths = [loader.model_source] + [loader.checkpoints / f'step_{n:04d}.pt' for n in range(1, 211)]
    return {p.name: sha(p) for p in paths}

## Fixed quadrature banks

def bank_item(x,w):
    return dict(xyz=np.asarray(x,dtype=np.float64),w=np.asarray(w,dtype=np.float64),
        ep=np.zeros((len(x),6),np.float32),kappa=np.zeros(len(x),np.float32))


def initial_banks(seed,monitor_points,gate_points,bottom_nx,bottom_ny,volume_counts):
    counts=None if volume_counts is None else dict(volume_counts)
    coords,masses=generate_points(seed=seed,counts=counts)
    mcoords,mmasses=generate_points(seed=seed+1000,counts=MONITOR_COUNTS)
    def vol_from_parts(xyz,weights):
        xx=np.concatenate([xyz[s] for s in VOLS])
        ww=np.concatenate([np.full(len(xyz[s]),VOLUME_M3*weights[s]/len(xyz[s])) for s in VOLS])
        return xx,ww
    train_x,train_w=vol_from_parts(coords,masses)
    mon_x,mon_w=vol_from_parts(mcoords,mmasses)
    bottom_x,bottom_w=bottom_gauss(bottom_nx,bottom_ny)
    gate_x=uniform_volume(gate_points,seed+2010)
    banks=dict(train=bank_item(train_x,train_w),monitor=bank_item(mon_x,mon_w),
               gate=bank_item(gate_x,np.full(len(gate_x),VOLUME_M3/len(gate_x))),
               bottom_release=bank_item(bottom_x,bottom_w))
    for face in FACES:
        banks[face]=bank_item(mcoords[face],np.ones(len(mcoords[face]))/len(mcoords[face]))
    banks['bottom_check']=bank_item(mcoords['bottom'],np.ones(len(mcoords['bottom']))/len(mcoords['bottom']))
    return banks


def _stratified_volume_bank(seed, volume_counts):
    # Identical disjoint strata and physical volume weighting as the train bank.
    counts=dict(DEFAULT_COUNTS)
    for name in VOLS:
        counts[name]=int(volume_counts[name])
    xyz, masses=generate_points(seed=seed, counts=counts)
    xx=np.concatenate([xyz[name] for name in VOLS])
    ww=np.concatenate([
        np.full(len(xyz[name]),VOLUME_M3*masses[name]/len(xyz[name]))
        for name in VOLS
    ])
    return bank_item(xx,ww)


def _bank_fingerprint(bank):
    h=hashlib.sha256()
    for name in ('xyz','w'):
        arr=np.ascontiguousarray(bank[name],dtype=np.float64)
        h.update(np.array(arr.shape,dtype=np.int64).tobytes())
        h.update(arr.tobytes())
    return h.hexdigest()


class AmbientThermal:
    def temperature(self,xyz,time_s,with_grad=False):
        return xyz.new_full((len(xyz),1),298.)


## Incremental solver

class FullEnergyCampaign:
    def __init__(self,config=None,resume=False):
        c=dict(DEFAULTS)
        if config is not None:
            bad=set(config)-set(c)
            if bad:raise ValueError(f'Unknown config keys {bad}')
            c.update(config)
        self.c=c
        self.here=Path(__file__).resolve().parent
        self.project=self.here.parent.parent
        self.root = Path(c['results_root'] or LOCAL_RUNS) / c['run_name']
        self.times = load_time_grid(c['time_grid'] or BEST_RUN / 'time_grid_s.npy')
        self.device=torch.device(c['device'])
        if self.device.type=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; specify device=cpu for local smoke test')
        torch.manual_seed(c['seed']);np.random.seed(c['seed']);random.seed(c['seed'])
        self.dtype=torch.float32
        self.material=MechanicalMaterial(dtype=self.dtype).to(self.device)
        self.phys=EnergyPhysics(self.material,c['lc'],c['uc'])
        self.thermal = make_thermal_loader(c['thermal_best_run'], self.device)
        self.thermal_identity = thermal_identity(self.thermal)
        self.ambient=AmbientThermal()
        self.banks=initial_banks(c['seed'],c['monitor_points'],c['gate_points'],
          c['release_bottom_nx'],c['release_bottom_ny'],c['volume_counts'])
        if c['eval_seed'] != c['seed']:
            common=initial_banks(c['eval_seed'],c['monitor_points'],c['gate_points'],
                c['release_bottom_nx'],c['release_bottom_ny'],c['volume_counts'])
            for key in self.banks:
                if key not in ('train','monitor'):
                    self.banks[key]=common[key]
            del common
        for k,offset in (('validation_A',3000),('validation_B',4000)):
            self.banks[k]=_stratified_volume_bank(c['eval_seed']+offset,c['validation_counts'])
        for name in ('train','monitor','validation_A','validation_B'):
            bank=self.banks[name]
            if not np.isclose(bank['w'].sum(),VOLUME_M3,rtol=1.e-6):
                raise RuntimeError(f'{name}: volume quadrature weights do not sum to domain volume')
        self.bank_hashes={k:_bank_fingerprint(v) for k,v in self.banks.items()}
        self.clamped=MechanicsEnergyPINN(hidden_width=c['width'],hidden_layers=c['layers'],
            lc=c['lc'],uc=c['uc']).to(self.device,dtype=self.dtype)
        self.release=None
        self.phase='loading';self.level=0;self.release_stage=0
        self.weak_reference=None;self.reaction_audit=None
        self.ledger=[];self.wall_training_s=0.
        self.root.mkdir(parents=True,exist_ok=True)
        self.snapshots=self.root/'checkpoints';self.snapshots.mkdir(exist_ok=True)
        self.config_hash=self._config_hash()
        if int(c['plateau_checks']) >= int(c['early_stop_checks']):
            raise ValueError('plateau_checks must be smaller than early_stop_checks')
        if resume:
            self._resume()
            self._save_anchor_manifest(verify_only=True)
        else:
            if (self.root/'latest.pt').exists():
                raise RuntimeError(f'{self.root} contains latest.pt; set resume=True or a fresh run_name')
            self._save_anchor_manifest(verify_only=False)
            check_energy_stress_consistency(self.phys,device=self.device,dtype=torch.float64)
            print('Nonzero-history J2 energy parity:',
                  verify_incremental_energy_with_nonzero_history(self.phys,device=self.device))
            atomic_json(self.root/'manifest.json',dict(config=c,config_hash=self.config_hash,
              bank_hashes=self.bank_hashes,thermal_loader_identity=self.thermal_identity,
              note='Physics-only training with independent quadrature banks and frozen weak reaction.'))
            np.save(self.root/'time_grid_s.npy',self.times)
            self._checkpoint('initial')

    def _config_hash(self):
        values = dict(self.c)
        sources = [self.here / p for p in (
            'mechanics_energy_model.py', 'mechanics_energy_datagen.py',
            'mechanics_energy_physics.py', 'mechanics_energy_train.py')]
        sources += [self.here.parent / p for p in (
            'mechanical_material.py', 'j2_torch.py', 'thermal_loader.py')]
        sources += sorted((self.project / 'FEM_Mechanics' / 'material').glob('*.py'))
        sources += sorted((self.project / 'FEM_Mechanics' / 'material').glob('*.csv'))
        values['source_sha256'] = {str(p.relative_to(self.project)): sha(p) for p in sources}
        values['time_grid_sha256'] = hashlib.sha256(self.times.tobytes()).hexdigest()
        values['thermal_identity'] = self.thermal_identity
        payload=json.dumps(values,sort_keys=True,default=json_safe).encode()
        return hashlib.sha256(payload).hexdigest()

    def _save_anchor_manifest(self,verify_only):
        # Save the fixed points and weights for restart verification.
        path=self.root/'quadrature_anchors_v3.npz'
        selected=tuple(self.banks)
        if verify_only:
            if not path.is_file():
                raise FileNotFoundError(f'Missing immutable quadrature-bank archive: {path}')
            with np.load(path,allow_pickle=False) as z:
                for name in selected:
                    bank=self.banks[name]
                    if (not np.array_equal(z[f'{name}_xyz'],bank['xyz'])
                        or not np.array_equal(z[f'{name}_w'],bank['w'])):
                        raise RuntimeError(f'{name}: immutable quadrature anchors changed')
            return
        if path.exists():
            raise RuntimeError(f'Cannot overwrite existing quadrature archive: {path}')
        contents={}
        for name in selected:
            contents[f'{name}_xyz']=self.banks[name]['xyz']
            contents[f'{name}_w']=self.banks[name]['w']
        np.savez_compressed(path,**contents)
        atomic_json(self.root/'quadrature_bank_hashes_v3.json',self.bank_hashes)

    def _state(self):
        return dict(config_hash=self.config_hash,phase=self.phase,level=self.level,
           release_stage=self.release_stage,
           model_state={k:v.detach().cpu().clone() for k,v in self.clamped.state_dict().items()},
           release_state=(None if self.release is None else
             {k:v.detach().cpu().clone() for k,v in self.release.state_dict().items()}),
           banks={key:dict(ep=item['ep'],kappa=item['kappa']) for key,item in self.banks.items()},
           bank_hashes=self.bank_hashes,
           weak_reference=self.weak_reference,reaction_audit=self.reaction_audit,
           ledger=self.ledger,wall_training_s=self.wall_training_s,
           rng_torch=torch.get_rng_state(),rng_numpy=np.random.get_state(),
           rng_python=random.getstate(),rng_cuda=(torch.cuda.get_rng_state(self.device) if self.device.type=='cuda' else None))

    def _checkpoint(self,name):
        payload=self._state()
        atomic_torch(self.snapshots/(name+'.pt'),payload)
        atomic_torch(self.root/'latest.pt',payload)
        atomic_json(self.root/'status.json',dict(phase=self.phase,level=self.level,
           time_s=float(self.times[self.level]),release_stage=self.release_stage,
           completed_records=len(self.ledger),wall_training_s=self.wall_training_s,
           last_record=self.ledger[-1] if self.ledger else None))

    def _resume(self):
        file=self.root/'latest.pt'
        if not file.is_file():raise FileNotFoundError(file)
        state=torch.load(file,map_location='cpu',weights_only=False)
        if state['config_hash']!=self.config_hash:
            raise RuntimeError('Resume config changed; refuse inconsistent weights/history. Use the same training configuration.')
        if state.get('bank_hashes')!=self.bank_hashes:
            raise RuntimeError('Resume aborted: quadrature anchor hashes changed')
        self.phase=state['phase'];self.level=int(state['level']);self.release_stage=int(state['release_stage'])
        self.clamped.load_state_dict(state['model_state'])
        if state['release_state'] is not None:
            self.release=ReleaseCorrectionPINN(self.clamped,self.c['width'],self.c['layers']).to(self.device,dtype=self.dtype)
            self.release.load_state_dict(state['release_state'])
        if set(state['banks'])!=set(self.banks):
            raise RuntimeError('Resume aborted: J2 history bank keys changed')
        for key,v in state['banks'].items():
            if (np.shape(v['ep'])!=np.shape(self.banks[key]['ep'])
                or np.shape(v['kappa'])!=np.shape(self.banks[key]['kappa'])):
                raise RuntimeError(f'Resume aborted: history shape mismatch for {key}')
            self.banks[key]['ep']=v['ep'];self.banks[key]['kappa']=v['kappa']
        self.weak_reference=state['weak_reference'];self.reaction_audit=state['reaction_audit']
        self.ledger=state['ledger'];self.wall_training_s=state['wall_training_s']
        torch.set_rng_state(state['rng_torch']);np.random.set_state(state['rng_numpy'])
        random.setstate(state['rng_python'])
        if self.device.type=='cuda' and state['rng_cuda'] is not None:
            torch.cuda.set_rng_state(state['rng_cuda'],self.device)
        print('RESUMED',self.phase,'level',self.level,'release_stage',self.release_stage)

    def _prepare(self,key,temperature,time_s):
        v=self.banks[key]
        return self.phys.prepare(v['xyz'],v['w'],temperature,time_s,
            device=self.device,dtype=self.dtype,history=(
             torch.as_tensor(v['ep'],device=self.device,dtype=self.dtype),
             torch.as_tensor(v['kappa'],device=self.device,dtype=self.dtype)))

    def _history_commit(self,model,temperature,time_s):
        updated={}
        for name,v in self.banks.items():
            prepared=self._prepare(name,temperature,time_s)
            ep,k=self.phys.history_for_commit(model,prepared)
            ep=ep.cpu().numpy();k=k.cpu().numpy()
            if (not np.all(np.isfinite(ep)) or not np.all(np.isfinite(k)) or
                np.any(k+1.e-8<v['kappa']) or np.any(k< -1.e-8)):
                raise RuntimeError(f'Constitutive history invalid on {name}; NOT committed')
            updated[name]=(ep,k)
        for name,(ep,k) in updated.items():
            self.banks[name]['ep']=ep;self.banks[name]['kappa']=k

    def _diagnostics(self,model,temperature,time_s,potential_mode,frac):
        gate=self._prepare('gate',temperature,time_s)
        f=self.phys.fields(model,gate);w=gate.weights_m3
        k=f['kappa'];T=f['T']
        output={
          'gate_energy_J':float(torch.dot(w,f['total_density'])),
          'gate_plastic_fraction_pct':float((w[k>1.e-4].sum()/w.sum()*100).cpu()),
          'gate_cool_plastic_pct':float((w[(k>1.e-4)&(T<350)].sum()/w.sum()*100).cpu()),
          'gate_mean_kappa':float(torch.dot(w,k)/w.sum()),
          'gate_max_kappa':float(k.max()),
          'gate_elastic_J':float(torch.dot(w,f['elastic_density'])),
          'gate_plastic_work_J':float(torch.dot(w,f['plastic_density'])),
        }
        output['gate_yield_max_positive_MPa']=float((f['von_mises']-self.material.yield_stress(T,k)).clamp_min(0).max()/1e6)
        output['gate_dissipation_J']=float(torch.dot(w,f['dissipation_density']))
        output['gate_hardening_increment_J']=float(torch.dot(w,f['hardening_density']))
        # All faces are independent, persistent history locations.
        free_end=(potential_mode=='release' and frac==0.)
        if free_end: face_fields={};net_force=np.zeros(3);net_moment=np.zeros(3)
        for face in FACES:
            pdata=self._prepare(face,temperature,time_s)
            pfields=self.phys.fields(model,pdata)
            from j2_torch import kelvin_to_matrix
            axis,sign=NORMALS[face]
            t=kelvin_to_matrix(pfields['stress'])[:,:,axis]*sign
            output['traction_'+face+'_rms_MPa']=float(t.square().sum(-1).mean().sqrt()/1e6)
            if free_end:
                x=self.banks[face]['xyz'];wf=np.full(len(x),face_areas()[face]/len(x));tr=t.cpu().numpy()
                net_force+=np.einsum('n,ni->i',wf,tr)
                net_moment+=np.einsum('n,ni->i',wf,np.cross(x-DIMS/2,tr))
                face_fields.update({face+'_xyz_m':x,face+'_weights_m2':wf,face+'_traction_Pa':tr})
        if potential_mode=='clamped':
            b=self._prepare('bottom_check',temperature,time_s)
            with torch.no_grad():u=model(b.X)*self.c['uc']
            output['bottom_max_um']=float(u.abs().max()*1e6)
        else:
            # In release, bottom should be free, and six corner pin gauges exact.
            bdata=self._prepare('bottom_release',temperature,time_s)
            bf=self.phys.fields(model,bdata)
            bt=-kelvin_to_matrix(bf['stress'])[:,:,2]
            output['traction_bottom_rms_MPa']=float((torch.dot(bdata.weights_m3,bt.square().sum(-1))/bdata.weights_m3.sum()).sqrt()/1e6)
            v=self.banks['bottom_release']['xyz']
            if free_end:
                wf=self.banks['bottom_release']['w'];tr=bt.cpu().numpy()
                net_force+=np.einsum('n,ni->i',wf,tr)
                net_moment+=np.einsum('n,ni->i',wf,np.cross(v-DIMS/2,tr))
                face_fields.update(bottom_xyz_m=v,bottom_weights_m2=wf,bottom_traction_Pa=tr)
                output.update(net_boundary_force_N=float(np.linalg.norm(net_force)),net_boundary_moment_Nm=float(np.linalg.norm(net_moment)))
                atomic_npz(self.root/'released_face_fields.npz',**face_fields,net_force_N=net_force,net_moment_Nm=net_moment)
            C=np.array([[0,0,0],[DIMS[0],0,0],[0,DIMS[1],0]],dtype=float)
            with torch.no_grad():
                u=model(torch.as_tensor(C,device=self.device,dtype=self.dtype)/self.c['lc'])*self.c['uc']
            output['release_pin_max_um']=float(torch.stack((u[0].abs().max(),u[1,1:].abs().max(),u[2,2].abs())).max()*1e6)
        output['traction_area_RMS_MPa']=traction_score(output, include_bottom=(potential_mode=='release' and frac==0.0))
        # Independent fixed weak variations (NOT a convergence certificate).
        if potential_mode=='release':
            if self.weak_reference is None:
                raise RuntimeError('Weak reaction not initialized')
            output.update(weak_release_independent_tests(
                self.banks['gate']['xyz'],self.banks['gate']['w'],
                f['stress'].detach().cpu().numpy(),
                self.weak_reference['gate']['stress_c'],frac))
            prep=self._prepare('gate',self.ambient,time_s)
            fixed=self._weak_for('gate',prep)
            with torch.enable_grad():
                values=weak_release_potential(self.phys,model,prep,fixed,frac,
                                              training=False)
            output['weak_reaction_work_J']=float(values['weak_reaction_work_J'].detach())
            output['external_work_J']=float(values['external_work_J'].detach())
            output['gate_potential_J']=float(values['potential_J'].detach())
        else:
            output.update(independent_weak_work_tests(
                self.banks['gate']['xyz'],self.banks['gate']['w'],
                f['stress'].detach().cpu().numpy(),mode='clamped'))
            output['gate_potential_J']=output['gate_energy_J']
        return output

    def _weak_for(self,key,prepared):
        if self.weak_reference is None or key not in self.weak_reference:
            raise RuntimeError(f'Missing frozen weak reaction on point bank {key}')
        source=self.weak_reference[key]
        stress=torch.as_tensor(source['stress_c'],device=self.device,dtype=self.dtype)
        strain=torch.as_tensor(source['strain_c'],device=self.device,dtype=self.dtype)
        if stress.shape != prepared.ep_old.shape or strain.shape != prepared.ep_old.shape:
            raise RuntimeError(f'Frozen reaction does not match current {key} coordinates')
        return dict(stress_c=stress,strain_c=strain)

    def _train(self,model,temperature,time_s,stage,frac=0.):
        is_first=(stage=='loading' and self.level==0)
        is_release=stage=='releasing'
        epochs=(self.c['first_adam_steps'] if is_first else
                self.c['release_adam_steps'] if is_release else
                self.c['closing_adam_steps'] if stage=='closing' else
                self.c['later_adam_steps'])
        limit=(self.c['first_time_cap_s'] if is_first else
               self.c['release_time_cap_s'] if is_release else
               self.c['closing_time_cap_s'] if stage=='closing' else
               self.c['later_time_cap_s'])
        lr=(self.c['learning_rate_first'] if is_first else
            self.c['learning_rate_release'] if is_release else
            self.c['learning_rate_later'])
        train=self._prepare('train',temperature,time_s)
        monitor=self._prepare('monitor',temperature,time_s)
        if is_release:
            frozen_train=self._weak_for('train',train)
            frozen_monitor=self._weak_for('monitor',monitor)
            def objective(p,train_flag):
                frozen=(frozen_train if p is train else frozen_monitor)
                return weak_release_potential(self.phys,model,p,frozen,frac,
                                              training=train_flag)
            parameters=list(model.correction_parameters())
        else:
            def objective(p,train_flag):
                r=self.phys.integral(model,p,training=train_flag)
                r['potential_J']=r['total_J']
                return r
            parameters=list(model.parameters())
        optimizer=torch.optim.Adam(parameters,lr=lr)
        scheduler=(torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,mode='min',factor=.5,patience=int(self.c['plateau_checks']),
            threshold=float(self.c['monitor_abs_tolerance_J']),threshold_mode='abs',
            min_lr=self.c['minimum_lr']) if self.c['use_scheduler'] else None)
        model.train()
        def evalmon():
            model.eval()
            with torch.enable_grad():
                value=float(objective(monitor,False)['potential_J'].detach())
            model.train()
            return value
        start_mon=evalmon()
        with torch.enable_grad():
            start_train=float(objective(train,False)['potential_J'].detach())
        best_mon=start_mon
        best_state=copy.deepcopy(model.state_dict())
        sync(self.device)
        t0=time.monotonic();steps=0;since_best=0;lr_reductions=0
        stop_reason='max_updates'
        log=[]
        for it in range(1,int(epochs)+1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            values=objective(train,True)
            loss=values['potential_J']
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite energy (history NOT committed)')
            loss.backward()
            gradnorm=torch.nn.utils.clip_grad_norm_(parameters,self.c['grad_clip'])
            if not torch.isfinite(gradnorm):raise RuntimeError('Nonfinite gradient (history NOT committed)')
            optimizer.step();steps=it
            if it==1 or it%self.c['monitor_every']==0 or it==epochs:
                current=evalmon()
                if not np.isfinite(current):raise RuntimeError('Nonfinite independent monitor')
                # Both objectives are computed with the same post-update weights
                # and the same pre-increment history. This is a genuine
                # quadrature gap, not the pre-update loss used for backward().
                with torch.enable_grad():
                    synchronized_train=float(objective(train,False)['potential_J'].detach())
                log.append(dict(step=it,monitor_J=current,train_potential_J=synchronized_train,
                                lr=float(optimizer.param_groups[0]['lr']),gradient_norm=float(gradnorm)))
                # Best checkpoint by INDEPENDENT energy, never FEM error.
                if current < best_mon-float(self.c['monitor_abs_tolerance_J']):
                    best_mon=current;best_state=copy.deepcopy(model.state_dict());since_best=0
                else:since_best+=1
                prior_lr=float(optimizer.param_groups[0]['lr'])
                if scheduler is not None: scheduler.step(current)
                new_lr=float(optimizer.param_groups[0]['lr'])
                if new_lr < prior_lr*(1.-1.e-8):
                    lr_reductions+=1
                log[-1]['lr_after_scheduler']=new_lr
                log[-1]['stale_checks']=since_best
                if (it >= (self.c['minimum_first_steps'] if is_first else self.c['minimum_later_steps'])
                   and since_best >= self.c['early_stop_checks']):
                    stop_reason=('early_stop_after_lr_schedule' if scheduler is not None else 'early_stop_monitor');break
                if time.monotonic()-t0>limit:
                    stop_reason='time_cap';break
        model.load_state_dict(best_state);model.eval()
        sync(self.device)
        elapsed=time.monotonic()-t0;self.wall_training_s+=elapsed
        improved=(start_mon-best_mon) > float(self.c['monitor_abs_tolerance_J'])
        # Restore the best monitor-selected checkpoint BEFORE final diagnostics.
        with torch.enable_grad():
            selected_train=float(objective(train,False)['potential_J'].detach())
        return dict(epochs=steps,train_time_s=elapsed,monitor_start_J=start_mon,
                    monitor_best_J=best_mon,train_start_J=start_train,
                    train_selected_J=selected_train,improvement_J=start_mon-best_mon,
                    monitor_improved=bool(improved),zero_improvement=bool(not improved),
                    lr_reductions=int(lr_reductions),final_lr=float(optimizer.param_groups[0]['lr']),
                    stop_reason=stop_reason,monitor_history=log)

    def _quadrature_diagnostics(self,model,temperature,time_s,stage,frac):
        # Evaluate selected weights on each independent bank before history
        # commit. All four banks carry their own consistent (ep_n,kappa_n).
        results={}
        for name in ('train','monitor','validation_A','validation_B'):
            prep=self._prepare(name,temperature,time_s)
            with torch.enable_grad():
                if stage=='releasing':
                    values=weak_release_potential(
                        self.phys,model,prep,self._weak_for(name,prep),frac,
                        training=False)
                else:
                    values=self.phys.integral(model,prep,training=False)
                    values['potential_J']=values['total_J']
            for key in ('potential_J','elastic_J','plastic_J'):
                results[f'quad_{name}_{key}']=float(values[key].detach())
        a=results['quad_validation_A_potential_J']
        b=results['quad_validation_B_potential_J']
        t=results['quad_train_potential_J']
        m=results['quad_monitor_potential_J']
        v=(a+b)/2.
        ref=max(abs(v),1.e-12)
        results.update(
            quad_gap_monitor_pct=100.*(m-t)/max(abs(m),1.e-12),
            quad_gap_validation_A_pct=100.*(a-t)/max(abs(a),1.e-12),
            quad_gap_validation_B_pct=100.*(b-t)/max(abs(b),1.e-12),
            quad_gap_validation_mean_pct=100.*(v-t)/ref,
            quad_validation_disagreement_pct=100.*abs(a-b)/ref,
            quad_validation_mean_potential_J=v,
            quad_note='Same selected model and pre-commit J2 history on all banks; '
                      'potential includes frozen weak reaction during release')
        return results

    def _step(self,stage,level=None,release_stage=None):
        if stage=='loading':
            t=float(self.times[level]);temperature=self.thermal
            model=self.clamped;fraction=0.
        elif stage=='closing':
            t=12.0;temperature=self.ambient;model=self.clamped;fraction=0.
        else:
            t=12.0;temperature=self.ambient;model=self.release
            fraction=1.-float(release_stage)/self.c['release_stages']
        result=self._train(model,temperature,t,stage,fraction)
        quadrature=self._quadrature_diagnostics(model,temperature,t,stage,fraction)
        diagnostics=self._diagnostics(model,temperature,t,
                  'release' if stage=='releasing' else 'clamped',fraction)
        numerical_ok=(all(np.isfinite(v) for v in quadrature.values() if isinstance(v,(float,int)))
            and all(np.isfinite(v) for v in diagnostics.values() if isinstance(v,(float,int)))
            and diagnostics['gate_yield_max_positive_MPa'] <= 0.1
            and diagnostics.get('bottom_max_um',diagnostics.get('release_pin_max_um',0.)) <= 0.01
            and np.isfinite(diagnostics['gate_potential_J'])
            and np.isfinite(diagnostics['gate_max_kappa'])
            and diagnostics['gate_max_kappa']>=0)
        if not numerical_ok:raise RuntimeError('Gate numerical validity FAILED; no history committed')
        # This flag means demonstrated independent-monitor optimization progress,
        # NOT verified physical accuracy. Zero-improvement increments are flagged.
        verified=bool(result['monitor_improved'] and numerical_ok)
        if not verified and not self.c['allow_unverified_history']:
            raise RuntimeError('No independently improving checkpoint; strict mode stops without commit')
        self._history_commit(model,temperature,t)
        if stage=='loading':self.level=int(level)
        elif stage=='closing':self.phase='releasing'
        else:self.release_stage=int(release_stage)
        record=dict(stage=stage,level=self.level,time_s=t,
          release_fraction=fraction,training_verified=bool(verified),
          numerically_valid=bool(numerical_ok),
          verification_definition='finite fields + independent monitor improvement; NOT physical convergence',
          **
          {k:v for k,v in result.items() if k!='monitor_history'},**diagnostics,
          **quadrature)
        self.ledger.append(record)
        name=(f'level_{level:03d}' if stage=='loading' else
              'clamped_close' if stage=='closing' else
              f'release_{release_stage:02d}')
        atomic_json(self.root/'monitor_logs'/(name+'.json'),dict(name=name,monitor_history=result['monitor_history']))
        self._checkpoint(name)
        print(f'{name}: time={t:.4f} s | steps={result["epochs"]} | '
              f'{result["train_time_s"]:.1f}s | energy={diagnostics["gate_energy_J"]:.5e} J | '
              f'gap={quadrature["quad_gap_validation_mean_pct"]:+.2f}% | '
              f'val disagreement={quadrature["quad_validation_disagreement_pct"]:.2f}% | '
              f'monitor_progress={verified} | stop={result["stop_reason"]}',flush=True)

    def _begin_release(self):
        # Freeze stress and strain separately on each volume bank.
        self.weak_reference={}
        for name in ('train','monitor','validation_A','validation_B','gate'):
            prep=self._prepare(name,self.ambient,12.0)
            source=freeze_clamped_reaction(self.phys,self.clamped,prep)
            self.weak_reference[name]={key:val.cpu().numpy().copy()
                                       for key,val in source.items()}
        self.release=ReleaseCorrectionPINN(self.clamped,self.c['width'],self.c['layers']).to(
            device=self.device,dtype=self.dtype)
        checks={}
        for name in ('train','monitor','validation_A','validation_B','gate'):
            prep=self._prepare(name,self.ambient,12.0)
            checks[name]=lambda_one_stationarity(self.phys,self.release,prep,
                                                  self._weak_for(name,prep))
            if checks[name]['relative_gradient_mismatch']>self.c['lambda_one_tolerance']:
                raise RuntimeError(f'Weak reaction lambda=1 check FAILED on {name}: {checks[name]}')
        with torch.no_grad():
            p=self._prepare('train',self.ambient,12.0)
            max_zero_correction=float((self.release(p.X)-self.release.base(p.X)).abs().max()*self.c['uc'])
        if max_zero_correction>1.e-12:
            raise RuntimeError('Release corrector does not start at zero')
        extension_checks={}
        for name in ('train','monitor','validation_A','validation_B','gate'):
            extension_checks[name]=weak_reaction_extension_audit(
                self.banks[name]['xyz'],self.banks[name]['w'],
                self.weak_reference[name]['stress_c'])
            if extension_checks[name]['median_relative_extension_sensitivity'] > self.c['reaction_extension_warn_relative']:
                print(f'WARNING: {name} weak reaction extension sensitivity significant:',
                      extension_checks[name],flush=True)
        self.reaction_audit=dict(method='frozen_internal_virtual_work',
            extension_checks=extension_checks,
            has_pointwise_bottom_reaction=False,
            lambda_one_checks=checks,
            initial_zero_correction_m=max_zero_correction,
            caveat='Weak reaction is a true boundary support reaction only if clamped stress is weakly equilibrated')
        print('Weak reaction lambda=1 identity:',checks,flush=True)
        self._checkpoint('release_initialized')

    def summary_table(self):
        if not self.ledger:return []
        names=list(dict.fromkeys(k for row in self.ledger for k in row))
        with (self.root/'increment_metrics.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=names,lineterminator="\n");writer.writeheader();writer.writerows(self.ledger)
        atomic_json(self.root/'campaign_summary.json',dict(
            stage=self.phase,loading_levels=self.level,release_stage=self.release_stage,
            training_seconds=self.wall_training_s,records=len(self.ledger),
            flagged_unverified=sum(not r['training_verified'] for r in self.ledger),
            reaction_audit=self.reaction_audit,
            zero_improvement_records=sum(bool(r.get('zero_improvement',False)) for r in self.ledger),
            lr_reduction_events=sum(int(r.get('lr_reductions',0)) for r in self.ledger),
            note='Held-out validation banks with complete pointwise J2 histories. '
                 'Training_verified denotes monitor improvement only, not a convergence certificate.'))
        return self.ledger


## Training and output utilities

def sync(device):
    d=torch.device(device)
    if d.type=='cuda': torch.cuda.synchronize(d)


def face_areas():
    x,y,z=map(float,DIMS)
    ah=float(np.prod((HOT_HI-HOT_LO)[:2]))
    areas=dict(top_hot=ah,top_outside=x*y-ah,xmin=y*z,xmax=y*z,ymin=x*z,ymax=x*z)
    areas['bottom']=x*y
    return areas


def traction_score(row,include_bottom=False):
    areas=face_areas()
    if not include_bottom: areas.pop('bottom')
    return float(np.sqrt(sum(a*float(row['traction_'+f+'_rms_MPa'])**2
                             for f,a in areas.items())/sum(areas.values())))


def timing_add(root,label,seconds):
    p=Path(root)/'timing_events.json'; rows=read_json(p) if p.exists() else []
    rows.append(dict(event=label,wall_s=float(seconds)))
    atomic_json(p,rows)


def timed(campaign,label,fn):
    sync(campaign.device);t=time.perf_counter();fn();sync(campaign.device)
    timing_add(campaign.root,label,time.perf_counter()-t)


def advance(c,target,closure,release):
    # Do not start a release network during a clamped-only screening round.
    if target< c.level: return  # already advanced beyond this rung
    if c.phase=='loading':
        for lev in range(c.level+1,target+1):
            timed(c,'loading',lambda lev=lev:c._step('loading',level=lev))
        if target==380:
            def transition():
                c.phase='closing';c._checkpoint('loading_complete')
            timed(c,'loading',transition)
    if closure and c.phase=='closing':timed(c,'closure',lambda:c._step('closing'))
    if release and c.phase=='releasing':
        if c.release is None:timed(c,'release_setup',c._begin_release)
        for j in range(c.release_stage+1,release+1):
            timed(c,'release',lambda j=j:c._step('releasing',release_stage=j))
        if release==int(c.c['release_stages']):
            def complete():
                c.phase='done';c._checkpoint('complete')
            timed(c,'release',complete)
    t_io=time.perf_counter()
    c.summary_table()
    # Restore a conventional combined monitor log, assembled from atomic logs.
    logdir=c.root/'monitor_logs'
    tmp=c.root/'monitor_steps.jsonl.tmp'
    with tmp.open('w') as f:
        for r in c.ledger:
            name=(f"level_{r['level']:03d}" if r['stage']=='loading' else
                  'clamped_close' if r['stage']=='closing' else
                  f"release_{round((1-r['release_fraction'])*c.c['release_stages']):02d}")
            f.write(json.dumps(read_json(logdir/(name+'.json')))+'\n')
    os.replace(tmp,c.root/'monitor_steps.jsonl')
    timing_add(c.root,'summary_io',time.perf_counter()-t_io)


## Training entry point

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=4, choices=range(7))
    parser.add_argument('--device', default=default_device())
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after', type=int, choices=range(1, 381),
                        metavar='LEVEL', help='Stop at a clamped loading level (1-380)')
    args = parser.parse_args()
    root = LOCAL_RUNS / f'seed_{args.seed}'
    if args.resume and not (root / 'latest.pt').is_file():
        parser.error('No saved checkpoint to resume')
    if not args.resume and root.exists():
        parser.error(f'{root} already exists; use --resume or move it aside')
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    config = dict(seed=args.seed, device=str(device), run_name=root.name)
    start = time.perf_counter()
    campaign = FullEnergyCampaign(config, resume=args.resume)
    sync(device)
    timing_add(root, 'initialization_or_resume', time.perf_counter() - start)
    if args.stop_after is not None:
        if campaign.phase != 'loading' or campaign.level > args.stop_after:
            parser.error('Run has already advanced beyond the requested loading level')
        advance(campaign, args.stop_after, False, 0)
    else:
        advance(campaign, 380, True, 20)
    print('Saved results:', root)


if __name__ == '__main__':
    main()
