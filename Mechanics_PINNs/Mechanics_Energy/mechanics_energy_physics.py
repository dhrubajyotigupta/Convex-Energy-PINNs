"""Incremental thermo-elastoplastic energy and clamp release formulation.
The reduced incremental potential consists of elastic energy and plastic flow work, evaluated at the current temperature and fixed previous plastic state.
During clamp release, the potential includes the work of the frozen weak reaction from the ambient clamped state.
Stress and strain use Kelvin notation. Energy integration uses the complete volume quadrature in each optimization step."""

from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import torch

from j2_torch import j2_return, kelvin_to_matrix, von_mises

S2 = math.sqrt(2.)
IDENTITY = (1., 1., 1., 0., 0., 0.)

## Incremental state
@dataclass
class PreparedVolume:
    X: torch.Tensor               # dimensionless XYZ, (N,3)
    T: torch.Tensor               # current frozen thermal T (N,), K
    ep_old: torch.Tensor          # (N,6), dimensionless Kelvin plastic strain
    kappa_old: torch.Tensor       # (N,)
    weights_m3: torch.Tensor      # (N,), physical quadrature weights; sum volume

## Mechanical energy formulation
class EnergyPhysics:
    def __init__(self, material, lc=1.5e-3, uc=1.0e-4):
        self.material = material
        self.lc = float(lc)
        self.uc = float(uc)

    def prepare(self, xyz_m, weights_m3, thermal, time_s, *, device,
                dtype=torch.float32, history=None):
        """Prepare the temperature, quadrature and previous plastic state."""
        xyz = torch.as_tensor(xyz_m, device=device, dtype=dtype)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError('xyz_m must have shape (N,3)')
        w = torch.as_tensor(weights_m3, device=device, dtype=dtype).flatten()
        if w.shape != (len(xyz),) or (w <= 0).any():
            raise ValueError('weights_m3 must be positive and match point count')
        with torch.no_grad():
            T = thermal.temperature(xyz, float(time_s)).reshape(-1).detach()
        if history is None:
            ep = xyz.new_zeros((len(xyz), 6))
            kappa = xyz.new_zeros(len(xyz))
        else:
            ep, kappa = history
            ep = ep.detach().to(device=device, dtype=dtype)
            kappa = kappa.detach().to(device=device, dtype=dtype)
            if ep.shape != (len(xyz), 6) or kappa.shape != (len(xyz),):
                raise ValueError('Previous history must match SAME immutable coordinates')
        return PreparedVolume((xyz/self.lc).detach(), T, ep, kappa, w)

    @staticmethod
    def _grad(y, x, create_graph):
        return torch.autograd.grad(y.sum(), x, create_graph=create_graph,
                                   retain_graph=True)[0]

    def displacement_strain(self, model, X, *, create_graph=True):
        """Physical u[m] and Kelvin strain; one network evaluation on ALL X."""
        X = X.detach().requires_grad_(True)
        u_star = model(X)
        grads = torch.stack([
            self._grad(u_star[:, j], X, create_graph=create_graph)
            for j in range(3)
        ], dim=1) * (self.uc/self.lc)
        eps = torch.stack((
            grads[:, 0, 0], grads[:, 1, 1], grads[:, 2, 2],
            (grads[:, 1, 2] + grads[:, 2, 1])/S2,
            (grads[:, 0, 2] + grads[:, 2, 0])/S2,
            (grads[:, 0, 1] + grads[:, 1, 0])/S2,
        ), dim=1)
        return X, u_star*self.uc, eps

    def local_energy(self, strain, T, ep_old, kappa_old):
        """Compute the reduced incremental energy density and provisional J2 state.
        The strain derivative of the reduced potential must agree with the returned stress."""
        st = j2_return(strain, T, ep_old, kappa_old, self.material)
        I = strain.new_tensor(IDENTITY)
        elastic_strain = strain - st.ep - self.material.thermal_strain(T)[:, None]*I
        elastic = 0.5*(elastic_strain*st.stress).sum(dim=1)
        plastic = self.material.plastic_work_increment(T, kappa_old, st.delta_gamma)
        dissipation = self.material.yield_stress(T, torch.zeros_like(T))*st.delta_gamma
        hardening = plastic-dissipation
        return dict(total=elastic+plastic, elastic=elastic, plastic=plastic,
                    dissipation=dissipation, hardening=hardening), st

    def integral(self, model, data, *, training=True):
        """Integrate the incremental energy over the full volume quadrature."""
        _, u, strain = self.displacement_strain(model, data.X,
                                                create_graph=training)
        densities, st = self.local_energy(strain, data.T,
                                          data.ep_old, data.kappa_old)
        result = {name+'_J':torch.dot(data.weights_m3, val)
                  for name, val in densities.items()}
        return result

    def fields(self, model, data):
        """Independent point fields; gradients only wrt coordinates, not weights."""
        with torch.enable_grad():
            X,u,eps = self.displacement_strain(model, data.X, create_graph=False)
            densities,st = self.local_energy(eps,data.T,data.ep_old,data.kappa_old)
        return dict(xyz_m=(data.X*self.lc).detach(), T=data.T.detach(),
                    u_m=u.detach(), strain=eps.detach(), stress=st.stress.detach(),
                    kappa=st.kappa.detach(),ep=st.ep.detach(),
                    delta_gamma=st.delta_gamma.detach(),
                    von_mises=von_mises(st.stress.detach()),
                    **{k+'_density':v.detach() for k,v in densities.items()})

    def history_for_commit(self, model, data):
        """Return the plastic state corresponding to the accepted network."""
        f=self.fields(model,data)
        return f['ep'].clone(), f['kappa'].clone()

    def return_traction_rms(self, model, face_xyz, face_normal,
                            thermal, time_s, *, device, dtype, history=None):
        xyz = torch.as_tensor(face_xyz, device=device, dtype=dtype)
        weights = torch.full((len(xyz),), 1./len(xyz), device=device, dtype=dtype)
        prep=self.prepare(xyz, weights, thermal, time_s, device=device, dtype=dtype,
                          history=history)
        f=self.fields(model,prep)
        axis,sign=face_normal
        traction=kelvin_to_matrix(f['stress'])[:,:,axis]*sign
        return float(traction.square().mean().sqrt().cpu()/1e6)

    def returned_equilibrium_first_increment(self, model, xyz_m, thermal,
                                              time_s, *, device, dtype):
        """Independent true div(sigma_J2) at virgin history, units MPa/mm.
        Differentiates BOTH the mechanical network and the frozen thermal network spatially."""
        xyz=torch.as_tensor(xyz_m,device=device,dtype=dtype).detach().requires_grad_(True)
        if xyz.ndim!=2 or xyz.shape[1]!=3:raise ValueError('xyz must be (N,3)')
        X=xyz/self.lc
        us=model(X)*self.uc
        derivatives=torch.stack([self._grad(us[:,j],xyz,True) for j in range(3)],dim=1)
        strain=torch.stack((
            derivatives[:,0,0],derivatives[:,1,1],derivatives[:,2,2],
            (derivatives[:,1,2]+derivatives[:,2,1])/S2,
            (derivatives[:,0,2]+derivatives[:,2,0])/S2,
            (derivatives[:,0,1]+derivatives[:,1,0])/S2,
        ),dim=1)
        T=thermal.temperature(xyz,time_s,with_grad=True).reshape(-1)
        state=j2_return(strain,T,torch.zeros_like(strain),
                        torch.zeros_like(T),self.material)
        s=kelvin_to_matrix(state.stress)
        residual=torch.stack([
            sum(self._grad(s[:,i,j],xyz,False)[:,j] for j in range(3))
            for i in range(3)
        ],dim=1)
        return float(residual.detach().square().mean().sqrt().cpu()/1e9)

    def independent_metrics(self, model, volume, faces, bottom,
                            thermal, time_s, *, device, dtype,
                            residual_xyz=None, plastic_threshold=1e-4,
                            cool_temperature=350.):
        f=self.fields(model,volume)
        T=f['T'];k=f['kappa'];w=volume.weights_m3
        total_w=float(w.sum())
        metrics={
            'potential_J':float(torch.dot(w,f['total_density'])),
            'elastic_J':float(torch.dot(w,f['elastic_density'])),
            'plastic_flow_work_J':float(torch.dot(w,f['plastic_density'])),
            'plastic_dissipation_J':float(torch.dot(w,f['dissipation_density'])),
            'hardening_increment_J':float(torch.dot(w,f['hardening_density'])),
            'plastic_volume_pct':float(100*w[k>plastic_threshold].sum()/w.sum()),
            'cool_plastic_volume_pct':float(100*w[(k>plastic_threshold)&(T<cool_temperature)].sum()/w.sum()),
            'kappa_volume_mean':float(torch.dot(w,k)/w.sum()),
            'laser_hot_fraction_pct':float(100*w[T>350].sum()/w.sum())}
        tractions={}
        for name,(coords,normal) in faces.items():
            tractions[name]=self.return_traction_rms(model,coords,normal,thermal,
                 time_s,device=device,dtype=dtype)
        metrics['face_traction_rms_MPa']=tractions
        metrics['top_traction_rms_MPa']=max(tractions[k] for k in ('top_hot','top_outside'))
        metrics['max_side_traction_rms_MPa']=max(tractions[k] for k in ('xmin','xmax','ymin','ymax'))
        xyz=torch.as_tensor(bottom,device=device,dtype=dtype)
        with torch.no_grad():
            bottom_u=model(xyz/self.lc)*self.uc
        metrics['bottom_max_um']=float(bottom_u.abs().max().cpu()*1e6)
        if residual_xyz is not None:
            metrics['returned_equilibrium_rms_MPa_mm']=self.returned_equilibrium_first_increment(
                model,residual_xyz,thermal,time_s,device=device,dtype=dtype)
        else:
            metrics['returned_equilibrium_rms_MPa_mm']=None
        return metrics

## Energy consistency verification
def check_energy_stress_consistency(physics, *, device='cpu', n=96, seed=773,
                                    dtype=torch.float64):
    """Verify that the incremental energy derivative agrees with the J2 stress."""
    gen=torch.Generator(device='cpu').manual_seed(seed)
    eps=(torch.randn(n,6,generator=gen,dtype=dtype)*0.002).to(device)
    eps[::3]*=0.005  # near-elastic states
    eps=eps.detach().requires_grad_(True)
    T=torch.tensor([298.,500.,850.,1250.,1600.],device=device,dtype=dtype)[
        torch.arange(n,device=device)%5]
    ep0=torch.zeros_like(eps)
    k0=torch.zeros(n,device=device,dtype=dtype)
    energies,st=physics.local_energy(eps,T,ep0,k0)
    derivative=torch.autograd.grad(energies['total'].sum(),eps)[0]
    err=derivative-st.stress
    max_abs=float(err.abs().max().detach().cpu())
    relative=float(err.square().sum().sqrt().detach().cpu()/
                   st.stress.square().sum().sqrt().clamp_min(1.).detach().cpu())
    # Relative scaling handles large high-temperature/low-stress cases.
    if not torch.isfinite(derivative).all() or (relative>3e-5 and max_abs>150.):
        raise AssertionError(f'Incremental energy derivative != J2 stress: '
                             f'max_abs={max_abs:.4g} Pa, relative={relative:.3g}')
    # Verify physically nonnegative dissipation + hardening for table hardening.
    if bool((energies['plastic']<-1e-3).any()):
        raise AssertionError('Negative plastic-flow work')
    return dict(max_stress_gradient_error_Pa=max_abs,
                relative_stress_gradient_error=relative,
                n_points=n,plastic_points=int(st.plastic.sum().item()))

## Clamp release formulation
def bottom_gauss(n_x=21,n_y=11,Lx=.04,Ly=.008):
    a,wa=np.polynomial.legendre.leggauss(int(n_x))
    b,wb=np.polynomial.legendre.leggauss(int(n_y))
    xx,yy=np.meshgrid(.5*(a+1)*Lx,.5*(b+1)*Ly,indexing='ij')
    W=(np.outer(wa,wb)*Lx*Ly/4).ravel()
    xyz=np.stack((xx.ravel(),yy.ravel(),np.zeros(len(W))),axis=1)
    assert np.all(W>0) and abs(W.sum()-Lx*Ly)<1e-16
    return xyz,W


def _rigid_basis(x,center):
    """(N,3,6): three translations and three rotations about center."""
    r=x-center[None,:]
    t=np.broadcast_to(np.eye(3).T,(len(x),3,3)).copy()
    rot=np.stack([np.cross(np.broadcast_to(e,r.shape),r)
                  for e in np.eye(3)],axis=2)
    return np.concatenate((t,rot),axis=2)


def freeze_clamped_reaction(physics, clamped_model, prepared):
    """Compute frozen sigma_c and epsilon_c on an immutable point bank.

    Previous committed J2 history is held fixed, and temperature is ambient.
    Frozen state tensors have NO gradients to the release network.
    """
    field = physics.fields(clamped_model, prepared)
    _, _, eps = physics.displacement_strain(clamped_model, prepared.X, create_graph=False)
    return dict(stress_c=field['stress'].detach().clone(),
                strain_c=eps.detach().clone())


def weak_release_potential(physics, release_model, prepared, frozen,
                           fraction, *, training=True):
    """Full-batch incremental energy minus lambda times frozen volume reaction.

    R is based on the correction strain eps(u_release)-eps(u_clamped).
    Subtracting the clamped strain makes external work zero at w=0.
    """
    result = physics.integral(release_model, prepared, training=training)
    _, _, eps = physics.displacement_strain(release_model, prepared.X,
                                           create_graph=training)
    dc = eps - frozen['strain_c']
    reaction = torch.dot(prepared.weights_m3,
                         (dc * frozen['stress_c']).sum(dim=1))
    result['weak_reaction_work_J'] = reaction
    result['external_work_J'] = float(fraction)*reaction
    result['potential_J'] = result['total_J'] - result['external_work_J']
    return result

## Independent release verification
def weak_reaction_extension_audit(xyz, weights, clamped_stress,
                                  L=(.04,.008,.004), amplitude_m=1.e-6):
    """Read-only test: same bottom trace, different interior virtual extensions.

    A nonzero difference probes the clamped weak-equilibrium residual. The
    relative metric is informative but is NOT a calibrated convergence test.
    """
    x=np.asarray(xyz,dtype=float);W=np.asarray(weights,dtype=float)
    S=np.asarray(clamped_stress,dtype=float)
    lx,ly,lz=L;A=amplitude_m;rows=[]
    xx,yy,zz=x.T
    for frequency in (1,2):
        ax=frequency*np.pi/lx;by=np.pi/ly
        sx=np.sin(ax*xx);cx=np.cos(ax*xx)
        sy=np.sin(by*yy);cy=np.cos(by*yy)
        for comp in range(3):
            g1=np.zeros((len(x),3,3));delta=np.zeros_like(g1)
            g1[:,comp,0]=-A*ax*sx*cy
            g1[:,comp,1]=-A*by*cx*sy
            delta[:,comp,0]=A*(zz/lz)*ax*cx*sy
            delta[:,comp,1]=A*(zz/lz)*by*sx*cy
            delta[:,comp,2]=A/lz*sx*sy
            def R(g):
                e=.5*(g+np.transpose(g,(0,2,1)))
                kel=np.stack((e[:,0,0],e[:,1,1],e[:,2,2],
                    np.sqrt(2.)*e[:,1,2],np.sqrt(2.)*e[:,0,2],
                    np.sqrt(2.)*e[:,0,1]),axis=1)
                return float(np.dot(W,np.sum(S*kel,axis=1)))
            a=R(g1);b=R(g1+delta)
            rows.append(dict(component=comp,frequency=frequency,
                extension_difference_J=b-a,
                relative=abs(b-a)/max(abs(a),abs(b),1e-12)))
    return dict(max_abs_extension_difference_J=max(abs(r['extension_difference_J']) for r in rows),
                median_relative_extension_sensitivity=float(np.median([r['relative'] for r in rows])),
                tested_pairs=len(rows))


def weak_release_independent_tests(xyz, weights, stress_kelvin, stress_clamped,
                                   fraction, *, L=(.04,.008,.004), amplitude_m=1.e-6):
    """Six independent release virtual-work probes, no pointwise reactions.

    Gradients use free virtual displacement fields. Their rigid correction to
    the 3-2-1 gauge does not change strain, so no explicit gauge subtraction
    is needed. Tests are not a complete weak-residual norm.
    """
    xyz=np.asarray(xyz,dtype=float);W=np.asarray(weights,dtype=float)
    S=np.asarray(stress_kelvin,dtype=float)-float(fraction)*np.asarray(stress_clamped,dtype=float)
    lx,ly,lz=L;A=float(amplitude_m);works=[]
    for j in range(6):
        comp=j%3; a=1.+j%2
        x,y,z=xyz.T
        kx=a*np.pi/lx;ky=np.pi/ly
        sx=np.sin(kx*x+.17);cx=np.cos(kx*x+.17)
        cy=np.cos(ky*y+.31);sy=np.sin(ky*y+.31)
        fac=.7+z/lz
        grad=np.zeros((len(xyz),3,3))
        grad[:,comp,0]=A*kx*cx*cy*fac
        grad[:,comp,1]=-A*ky*sx*sy*fac
        grad[:,comp,2]=A*sx*cy/lz
        ep=.5*(grad+np.transpose(grad,(0,2,1)))
        ek=np.stack((ep[:,0,0],ep[:,1,1],ep[:,2,2],
                     np.sqrt(2.)*ep[:,1,2],np.sqrt(2.)*ep[:,0,2],
                     np.sqrt(2.)*ep[:,0,1]),axis=1)
        works.append(float(np.dot(W,np.sum(S*ek,axis=1))))
    works=np.asarray(works)
    ref=250.e6*(lx*ly*lz)*A/lz
    return dict(weak_virtual_work_J=works.tolist(),
                weak_max_abs_work_J=float(np.max(np.abs(works))),
                weak_rms_work_J=float(np.sqrt(np.mean(works**2))),
                weak_normalized_rms=float(np.sqrt(np.mean(works**2))/ref))


def lambda_one_stationarity(physics, release_model, prepared, frozen):
    """Check that the exact zero corrector is stationary at lambda=1.

    This checks algebraic consistency of the discrete weak functional; it is
    NOT proof the clamped state is the converged continuum equilibrium.
    """
    params=list(release_model.correction_parameters())
    release_model.train()
    values=weak_release_potential(physics,release_model,prepared,frozen,1.,training=True)
    gin=torch.autograd.grad(values['total_J'],params,retain_graph=True)
    gre=torch.autograd.grad(values['weak_reaction_work_J'],params,retain_graph=True)
    gpot=torch.autograd.grad(values['potential_J'],params)
    norm=lambda gs:float(torch.sqrt(sum(q.detach().square().sum() for q in gs)))
    i=norm(gin);r=norm(gre);p=norm(gpot)
    return dict(relative_gradient_mismatch=p/max(i,r,1e-30),
                potential_gradient_norm=p,internal_gradient_norm=i,
                frozen_reaction_gradient_norm=r,
                lambda_1_potential_J=float(values['potential_J'].detach()))

## Rigid-body displacement projection
def l2_rigid_projection(x_quad,u_quad,weights,x_dof,u_dof):
    """Project out six rigid modes from a displacement field (no FEM fitting)."""
    xq=np.asarray(x_quad,dtype=float);uq=np.asarray(u_quad,dtype=float)
    w=np.asarray(weights,dtype=float)
    center=np.average(xq,axis=0,weights=w)
    Bq=_rigid_basis(xq,center)
    N=np.einsum('nai,naj,n->ij',Bq,Bq,w)
    b=np.einsum('nai,na,n->i',Bq,uq,w)
    coeff=np.linalg.solve(N,b)
    Bd=_rigid_basis(np.asarray(x_dof,dtype=float),center)
    return np.asarray(u_dof)-np.einsum('nai,i->na',Bd,coeff),coeff

## Independent weak equilibrium tests
def independent_weak_work_tests(xyz,weights,stress_kelvin,*,L=(.04,.008,.004),
                                bottom_xyz=None,bottom_weights=None,bottom_traction=None,
                                fraction=0.0,mode='clamped',amplitude_m=1.e-6):
    """Six prescribed (non-neural) virtual-displacement test functions.

    Strong-form div(sigma) is NOT calculated, and gradients of stored history
    fields are NOT approximated. The weak residual is physical virtual work
    R(v) = integral sigma:eps(v) - lambda*integral_bottom t0.v.
    Clamped tests vanish at z=0; release tests are 3-2-1-gauge-corrected.
    Gauge subtraction is a rigid motion and leaves symmetric strain unchanged.
    """
    xyz=np.asarray(xyz,dtype=float);W=np.asarray(weights,dtype=float)
    S=np.asarray(stress_kelvin,dtype=float)
    lx,ly,lz=L;A=float(amplitude_m)
    values=[]
    def scalar(x,mode_index,clamped):
        a=1.+(mode_index%2)
        xx,yy,zz=x[:,0],x[:,1],x[:,2]
        kx=a*np.pi/lx;ky=np.pi/ly
        sx=np.sin(kx*xx+.17);cx=np.cos(kx*xx+.17)
        cy=np.cos(ky*yy+.31);sy=np.sin(ky*yy+.31)
        zz_factor=zz/lz if clamped else (.7+zz/lz)
        g=A*sx*cy*zz_factor
        dg=np.stack((A*kx*cx*cy*zz_factor,
                     -A*ky*sx*sy*zz_factor,
                      A*sx*cy/lz),axis=1)
        return g,dg
    def corner_rigid_coeff(component,mode_index):
        corners=np.array([[0.,0.,0.],[lx,0.,0.],[0.,ly,0.]])
        v=np.zeros((3,3));v[:,component]=scalar(corners,mode_index,False)[0]
        a,b,c=v
        omega=np.array([-(c[2]-a[2])/ly,(b[2]-a[2])/lx,-(b[1]-a[1])/lx])
        return a,omega
    for j in range(6):
        comp=j%3
        clamped=(mode=='clamped')
        g,dg=scalar(xyz,j,clamped)
        grad=np.zeros((len(xyz),3,3));grad[:,comp,:]=dg
        strain=.5*(grad+np.transpose(grad,(0,2,1)))
        kelvin=np.stack((strain[:,0,0],strain[:,1,1],strain[:,2,2],
                         np.sqrt(2)*strain[:,1,2],
                         np.sqrt(2)*strain[:,0,2],
                         np.sqrt(2)*strain[:,0,1]),axis=1)
        internal=float(np.dot(W,np.sum(S*kelvin,axis=1)))
        external=0.
        if not clamped:
            if bottom_xyz is None or bottom_traction is None or bottom_weights is None:
                raise ValueError('Release weak tests require frozen bottom traction and full quadrature')
            bg=np.asarray(bottom_xyz,dtype=float)
            vb=np.zeros((len(bg),3))
            vb[:,comp]=scalar(bg,j,False)[0]
            a,omega=corner_rigid_coeff(comp,j)
            vb-=a[None,:]+np.cross(np.broadcast_to(omega,vb.shape),bg)
            external=float(fraction*np.sum(np.asarray(bottom_weights)[:,None]*
                                           np.asarray(bottom_traction)*vb))
        values.append(internal-external)
    val=np.asarray(values)
    # The reference is NOT a rigorous residual norm; it only makes the scale
    # comparable between checkpoints at the same volume and virtual field set.
    ref=250.e6*(lx*ly*lz)*amplitude_m/lz
    return dict(weak_virtual_work_J=val.tolist(),
                weak_max_abs_work_J=float(np.max(np.abs(val))),
                weak_rms_work_J=float(np.sqrt(np.mean(val**2))),
                weak_normalized_rms=float(np.sqrt(np.mean(val**2))/ref))

## Energy verification with plastic history
def verify_incremental_energy_with_nonzero_history(physics,device='cpu'):
    """Energy-strain derivative parity with J2 away from exact yield corners."""
    gen=torch.Generator().manual_seed(9182)
    dtype=torch.float64
    strain=(torch.randn(90,6,generator=gen,dtype=dtype)*.0012).to(device)
    T=torch.linspace(298.,1550.,len(strain),device=device,dtype=dtype)
    old_ep=(torch.randn(90,6,generator=gen,dtype=dtype)*2e-4).to(device)
    old_ep[:,:3]-=old_ep[:,:3].mean(dim=1,keepdim=True)
    k=torch.linspace(0.,.025,len(strain),device=device,dtype=dtype)
    strain.requires_grad_(True)
    pot,state=physics.local_energy(strain,T,old_ep,k)
    deriv=torch.autograd.grad(pot['total'].sum(),strain)[0]
    rel=(torch.linalg.vector_norm(deriv-state.stress)/
         torch.linalg.vector_norm(state.stress).clamp_min(1.))
    if not torch.isfinite(deriv).all() or float(rel.detach())>1.e-4:
        raise AssertionError(f'Nonzero-history energy stress mismatch relative={float(rel.detach())}')
    return dict(relative_energy_gradient_error=float(rel.detach()),
                maximum_absolute_stress_error_Pa=float((deriv-state.stress).detach().abs().max()),
                old_kappa_max=float(k.max()))
