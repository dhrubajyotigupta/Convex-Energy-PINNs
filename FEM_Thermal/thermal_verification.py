"""
Numerical convergence analysis of the thermal FEM solutions.

Evaluates spatial and temporal convergence, Richardson error estimates,
energy diagnostics and temperature probe histories.

Field differences are evaluated on common nested meshes.
Richardson error estimates apply to selected scalar quantities only.

The analysis uses saved FEM results without rerunning the solver.
"""
from __future__ import annotations
import argparse
import math
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from thermal_io import (FEMRun, RUN_DIRS, CATEGORIES, AMBIENT_K, uniform_tets, mass_inner, norm2, time_weights, signed_order, locate_point_barycentric)

## 1. Evaluation times and probe locations
FIXED_TIMES = (1.,2.,3.,3.5,5.,12.)
PROBE_PLOT_MM = [(10.,4.,4.),(20.,4.,4.),(30.,4.,4.)]

## 2. Global thermal diagnostics
def read_diagnostics(run):
    df = pd.read_csv(run.folder/'diagnostics.csv')
    needed = ['time_s','T_max_K','T_min_K','stored_enthalpy_J','relative_energy_imbalance']
    for col in needed:
        if col not in df:
            raise RuntimeError(f'{run.key}: missing diagnostics column {col}')
    if len(df) != len(run.times)-1:
        raise RuntimeError(f'{run.key}: diagnostic time count mismatch')
    np.testing.assert_allclose(df.time_s.to_numpy(),run.times[1:],atol=2e-8,rtol=0)
    return df

def scan_mean(df):
    """Arithmetic and time-weighted mean peak temperatures between 1 and 3 s."""
    s = df.loc[(df.time_s >= 1-1e-9)&(df.time_s <= 3+1e-9)]
    if len(s)<5 or abs(s.time_s.iloc[0]-1)>2e-8 or abs(s.time_s.iloc[-1]-3)>2e-8:
        raise RuntimeError('Scan-mean sampling requires exact 1s and 3s endpoints')
    time=s.time_s.to_numpy(float)
    temp=s.T_max_K.to_numpy(float)
    weighted=float(np.sum(.5*(temp[:-1]+temp[1:])*np.diff(time))/(time[-1]-time[0]))
    return float(temp.mean()), weighted

def global_summary(runs, diags, out):
    rows=[]
    for key,r in runs.items():
        d=diags[key]; avg,trapezoid=scan_mean(d)
        md=r.metadata
        rows.append(dict(run=key,folder=r.folder.name,nodes=len(r.xyz),tetrahedra=int(md['tetrahedra']),
                         steps=len(r.times)-1,dt_heat_s=float(md['heating_dt_s']),quadrature_degree=int(md['quadrature_degree']),
                         peak_global_K=float(md['overall_Tmax_K']),scan_peak_arithmetic_mean_1to3_K=avg,
                         scan_peak_time_weighted_mean_1to3_K=trapezoid,
                         min_T_all_reported_steps_K=float(d.T_min_K.min()),
                         final_excess_K=float(md['cooling_excess_K_at_end']),
                         max_rel_energy_imbalance=float(d.relative_energy_imbalance.max()),
                         max_liquid_indicator_mm3=float(d.get('liquid_indicator_mm3',pd.Series([0.])).max()),
                         wall_min=float(md['elapsed_wall_s'])/60.))
    tbl=pd.DataFrame(rows)
    tbl.to_csv(out/'run_summary.csv',index=False,float_format='%.11g')
    return tbl.set_index('run')

## 3. Scalar convergence and Richardson error estimation
def scalar_convergence(runs,diags,summary,out):
    rows=[]
    def add_scalar(title, a,b,c, r=2., center=AMBIENT_K):
        # a,b,c are coarse,medium,fine values, not run IDs.
        d1=b-a; d2=c-b
        info=signed_order(d1,d2,r=r)
        if np.isfinite(info['fine_error_est']):
            info['extrapolated']=c+d2/(r**info['observed_order']-1.)
        rows.append(dict(metric=title,coarse=float(a),medium=float(b),fine=float(c),
                         coarse_to_medium=float(d1),medium_to_fine=float(d2),
                         monotone=info['monotone'],order_p=info['observed_order'],
                         extrapolated_continuum_scalar=info['extrapolated'],
                         fine_error_K=info['fine_error_est'],fine_GCI_1p25_K=info['fine_GCI_K'],
                         fine_GCI_pct_of_rise=100*info['fine_GCI_K']/max(c-center,1e-12)))
    def s(run):
        return float(summary.loc[run,'scan_peak_arithmetic_mean_1to3_K'])
    add_scalar('Spatial scan-averaged peak at T2: M1/M2/M3',s('FEM2'),s('FEM5'),s('FEM7'))
    add_scalar('Temporal aligned peak at 1.25s, M2: T1/T2/T3',
               *[float(diags[k].loc[np.isclose(diags[k].time_s,1.25,atol=1e-9,rtol=0),'T_max_K'].iloc[0])
                 for k in ('FEM4','FEM5','FEM6')])
    add_scalar('Temporal aligned peak at 1.25s, M1: T1/T2/T3',
               *[float(diags[k].loc[np.isclose(diags[k].time_s,1.25,atol=1e-9,rtol=0),'T_max_K'].iloc[0])
                 for k in ('FEM1','FEM2','FEM3')])
    pd.DataFrame(rows).to_csv(out/'peak_Richardson_GCI.csv',index=False,float_format='%.11g')
    # Quadrature mean versus overall maximum: useful distinction.
    q4=s('FEM2');q8=s('FEM2_Q8')
    with (out/'verification_notes.txt').open('w') as f:
        f.write('Thermal FEM numerical convergence assessment.\n')
        f.write('Field norms below compare saved FEM solutions of the SAME sensible-heat PDE.\n')
        f.write('Spatial peak Richardson/GCI is a scalar estimate conditional on asymptotic regime.\n')
        f.write('No formal exact-field error bound is implied.\n\n')
        f.write(f'Quadrature scan-mean Q8-Q4 = {q8-q4:+.8g} K; ')
        f.write(f'quadrature global-maximum Q8-Q4 = {float(summary.loc["FEM2_Q8","peak_global_K"]-summary.loc["FEM2","peak_global_K"]):+.8g} K.\n')
        f.write('Source: nested M1/M2/M3 mesh vertices and time-matched saved HDF5 fields.\n')
        f.write('Scan mean: arithmetic mean over stored temperature maxima in [1,3]s.\n')
        f.write('The final simulation time is 12 s.\n')
        f.write('No claim of experimental physical validation or melt-pool prediction.\n')
    return rows

## 4. Stored enthalpy at the end of heating
def enthalpy_diagnostics(runs,diags,out):
    data=[]
    for key in runs:
        q=diags[key]
        matched=q.loc[np.isclose(q.time_s,3.,rtol=0,atol=2e-8)]
        if len(matched)!=1:
            raise RuntimeError(f'{key}: t=3s energy row not unique')
        data.append(dict(run=key,stored_enthalpy_at_3s_J=float(matched.stored_enthalpy_J.iloc[0])))
    d=pd.DataFrame(data)
    fine=float(d.loc[d.run=='FEM7','stored_enthalpy_at_3s_J'].iloc[0])
    d['diff_vs_FEM7_J']=d.stored_enthalpy_at_3s_J-fine
    d['relative_diff_vs_FEM7_pct']=100*d.diff_vs_FEM7_J/max(abs(fine),1e-20)
    d.to_csv(out/'enthalpy_at_3s.csv',index=False,float_format='%.11g')

## 5. Field convergence metrics
# Compare successive FEM solutions restricted to a common mesh.
def _corrections(A,B,C,tets,vol):
    # Successive corrections between coarse, medium and fine solutions.
    e1,e2=A-B,B-C
    return norm2(e1,tets,vol), norm2(e2,tets,vol),mass_inner(e1,e2,tets,vol),norm2(C-AMBIENT_K,tets,vol)

def _finish_acc(study,mesh,kind,acc,count):
    a,b,c,den=acc
    # Correction alignment and ratio of space-time L2 norms.
    cos = c/math.sqrt(max(a*b,1e-300))
    ratio=math.sqrt(a/max(b,1e-300))
    # Estimate convergence order only for aligned and decreasing corrections.
    order=math.log2(ratio) if cos>0 and ratio>1 else float('nan')
    return dict(study=study,common_mesh=mesh,kind=kind,time_levels=count,
                rel_L2_coarse_minus_mid_pct=100*math.sqrt(a/max(den,1e-300)),
                rel_L2_mid_minus_fine_pct=100*math.sqrt(b/max(den,1e-300)),
                correction_cosine=cos,correction_norm_ratio=ratio,
                indicative_order_p=order,
                order_validity=('aligned decreasing corrections; indicative only' if cos>0 and ratio>1
                                else ('aligned but increasing corrections; no convergence order' if cos>0
                                      else 'oscillatory field corrections; no order')))

def _fixedrow(study,t, mesh,err1,err2,den,Cdiff):
    return dict(study=study,time_s=t,common_mesh=mesh,
                rel_L2_coarse_minus_mid_pct=100*math.sqrt(err1/max(den,1e-300)),
                rel_L2_mid_minus_fine_pct=100*math.sqrt(err2/max(den,1e-300)),
                max_nodal_abs_mid_minus_fine_K=float(np.max(np.abs(Cdiff))))

## 6. Spatial convergence
# Compare M1, M2 and M3 using the same temporal discretization T2.
def spatial_field(runs):
    r1,r2,r3=runs['FEM2'],runs['FEM5'],runs['FEM7']
    m1,cvol1=uniform_tets(r1)
    m2,cvol2=uniform_tets(r2)
    i12=r1.map_to(r2);i13=r1.map_to(r3);i23=r2.map_to(r3)
    n1=len(r1.xyz);n2=len(r2.xyz)
    print(f'[NESTED] M1={n1:,} vertices in M2 and M3; M2={n2:,} vertices in M3. PASS',flush=True)
    # Local region: z = 3.5-4 mm and y = 2-6 mm.
    top_z=r2.xyz[m2,2].mean(axis=1)
    top_y=r2.xyz[m2,1].mean(axis=1)
    use=(top_z>=3.5e-3)&(top_y>=2e-3)&(top_y<=6e-3)
    topcells=m2[use]
    if not len(topcells):
        raise RuntimeError('Empty top-region tetra set')
    print(f'[REGION] {len(topcells):,} M2 tetrahedra inside top strip',flush=True)
    # Accumulate spatial integrals over the common time grid.
    full=np.zeros(4);pair=np.zeros(2);top=np.zeros(2)
    fixed=[];times=r1.times;w=time_weights(times)
    hot_times=times[times<=3+1e-9]
    hot_weights=time_weights(hot_times)
    for j,(t,weight) in enumerate(zip(times,w)):
        a=r1.read(t)
        bfull=r2.read(t);cfull=r3.read(t)
        A,B,C=a,bfull[i12],cfull[i13]
        aa,bb,ab,dd=_corrections(A,B,C,m1,cvol1)
        full+=weight*np.array([aa,bb,ab,dd])
        # Compare M2 and M3 on the M2 mesh.
        D=bfull-cfull[i23]; F=cfull[i23]-AMBIENT_K
        eb=norm2(D,m2,cvol2);db=norm2(F,m2,cvol2)
        pair+=weight*np.array([eb,db])
        if t<=3+1e-9:
            et=norm2(D,topcells,cvol2);dt=norm2(F,topcells,cvol2)
            top+=hot_weights[j]*np.array([et,dt])
        if any(abs(t-x)<2e-8 for x in FIXED_TIMES):
            fixed.append(_fixedrow('Spatial M1/M2/M3 on M1 at T2',t,'M1',aa,bb,dd,B-C))
            fixed.append(dict(study='Spatial M2/M3 on M2 at T2',time_s=t,common_mesh='M2',
                              rel_L2_coarse_minus_mid_pct=np.nan,
                              rel_L2_mid_minus_fine_pct=100*math.sqrt(eb/max(db,1e-300)),
                              max_nodal_abs_mid_minus_fine_K=float(np.max(np.abs(D)))))
        if j%60==0 or j==len(times)-1:
            print(f'[SPATIAL] {j+1}/{len(times)} levels (t={t:g}s)',flush=True)
    rows=[_finish_acc('Spatial M1/M2/M3 at T2','M1','entire volume, 0-12s',full,len(times)),
          dict(study='Spatial M2/M3 at T2',common_mesh='M2',kind='entire volume, 0-12s',
               time_levels=len(times),rel_L2_coarse_minus_mid_pct=np.nan,
               rel_L2_mid_minus_fine_pct=100*math.sqrt(pair[0]/pair[1]),
               correction_cosine=np.nan,correction_norm_ratio=np.nan,
               indicative_order_p=np.nan,order_validity='two levels only; no convergence order'),
          dict(study='Spatial M2/M3 at T2',common_mesh='M2',kind='top 0.5mm strip, y=2-6mm, 0-3s',
               time_levels=sum(times<=3+1e-9),rel_L2_coarse_minus_mid_pct=np.nan,
               rel_L2_mid_minus_fine_pct=100*math.sqrt(top[0]/max(top[1],1e-300)),
               correction_cosine=np.nan,correction_norm_ratio=np.nan,
               indicative_order_p=np.nan,order_validity='two levels only; local region, not global field')]
    return rows,fixed

## 7. Temporal convergence
# Compare T1, T2 and T3 on the same spatial mesh.
def temporal_field(runs,coarse,mid,fine,common_name):
    a,b,c=(runs[k] for k in (coarse,mid,fine))
    tet,vol=uniform_tets(a)
    mb=a.map_to(b);mc=a.map_to(c)
    # Use common time levels from the coarsest temporal discretization.
    t=a.times;wt=time_weights(t)
    accum=np.zeros(4);fixed=[]
    for j,(time,w) in enumerate(zip(t,wt)):
        A=a.read(time);B=b.read(time)[mb];C=c.read(time)[mc]
        aa,bb,ab,dd=_corrections(A,B,C,tet,vol)
        accum+=w*np.array([aa,bb,ab,dd])
        if any(abs(time-x)<2e-8 for x in FIXED_TIMES):
            fixed.append(_fixedrow('Temporal '+common_name+' T1/T2/T3',time,common_name,
                                   aa,bb,dd,B-C))
        if j%60==0 or j==len(t)-1:
            print(f'[TEMPORAL {common_name}] {j+1}/{len(t)} levels',flush=True)
    return _finish_acc('Temporal '+common_name+' T1/T2/T3',common_name,
                       'entire volume, 0-12s',accum,len(t)),fixed

## 8. Gradient convergence
def gradient_norms_at_selected_times(runs, out):
    """Compare temperature gradients after nodal restriction to common meshes."""
    pairs=[('M1',runs['FEM2'],runs['FEM5'],runs['FEM7']),
       ('M2',runs['FEM5'],runs['FEM7'],None)]
    rows=[]
    for mesh_label,base,mid,fin in pairs:
        tet,vol=uniform_tets(base)
        idxmid=base.map_to(mid)
        idxfin=base.map_to(fin) if fin is not None else None
        for t in (0.5,2.5,3.,4.5):
            aa=base.read(t);bb=mid.read(t)[idxmid]
            cc=fin.read(t)[idxfin] if fin is not None else None
            # Compare M2 and M3 temperature fields on the common mesh.
            diff=bb-cc if cc is not None else aa-bb
            reference=cc if cc is not None else bb
            numer=denom=0.
            chunk=60000
            for lo in range(0,len(tet),chunk):
                ids=tet[lo:lo+chunk]
                X=base.xyz[ids]                  # shape (cells,4,3)
                # Edge vectors as rows of the 3x3 Jacobian of nodal differences
                A=np.stack((X[:,1]-X[:,0],X[:,2]-X[:,0],X[:,3]-X[:,0]),axis=1)
                dv=diff[ids]
                rv=reference[ids]
                # Compute the constant P1 temperature gradient within each tetrahedron.
                gd=np.linalg.solve(A,(dv[:,1:]-dv[:,[0]])[...,None])[...,0]
                gr=np.linalg.solve(A,(rv[:,1:]-rv[:,[0]])[...,None])[...,0]
                numer+=float(np.sum(gd*gd)*vol)
                denom+=float(np.sum(gr*gr)*vol)
            rows.append(dict(time_s=t,common_mesh=mesh_label,comparison='FEM5 minus FEM7',
                             restricted_gradient_relative_L2_pct=100*math.sqrt(numer/max(denom,1e-300)),
                             explanation='gradient of nodal restriction; native fine-cell gradients excluded'))
            print(f'[GRAD] {mesh_label} t={t:g}s: {rows[-1]["restricted_gradient_relative_L2_pct"]:.4g}%',flush=True)
    pd.DataFrame(rows).to_csv(out/'restricted_gradient_comparison.csv',index=False,float_format='%.11g')

## 9. Temperature probe verification
# Read and compare temperature histories at common physical locations.
def load_probes(r):
    catalog=pd.read_csv(r.folder/'probe_locations.csv')
    if not catalog.point_id.is_unique:
        raise RuntimeError(f'{r.key}: duplicated probe IDs')
    nlev=len(r.times)
    arrays=[];all_ids=[]
    for cat in CATEGORIES:
        ids=catalog.loc[catalog.category==cat,'point_id'].to_numpy()
        n=len(ids)
        d=pd.read_csv(r.folder/f'probes_{cat}.csv',usecols=['step','time_s','point_id','T_K'])
        if len(d)!=nlev*n:
            raise RuntimeError(f'{r.key}: {cat} probe count mismatch')
        if not np.array_equal(d.step.to_numpy().reshape(nlev,n)[:,0],np.arange(nlev)):
            raise RuntimeError(f'{r.key}: {cat} probe step order mismatch')
        ids2=d.point_id.to_numpy().reshape(nlev,n)
        if not np.all(ids2==ids[None,:]):
            raise RuntimeError(f'{r.key}: {cat} probe location order mismatch')
        all_times=d.time_s.to_numpy().reshape(nlev,n)
        if np.max(abs(all_times-r.times[:,None]))>2e-8:
            raise RuntimeError(f'{r.key}: {cat} probe timestamps inconsistent')
        arrays.append(d.T_K.to_numpy(dtype=float).reshape(nlev,n));all_ids.extend(ids)
    arr=np.concatenate(arrays,axis=1)
    if not np.all(np.isfinite(arr)):
        raise RuntimeError(f'{r.key}: nonfinite probe temperature')
    return arr,np.asarray(all_ids),catalog.set_index('point_id').loc[all_ids]

def probes(runs,out,extra_probes=None):
    data={}
    print('[PROBES] Reading probe histories; this can take a little time...',flush=True)
    for key in ('FEM1','FEM2','FEM3','FEM4','FEM5','FEM6','FEM7'):
        arr,ids,cat=load_probes(runs[key]);data[key]=arr
        if key=='FEM1':
            base_ids=ids;catalog=cat
        elif not np.array_equal(ids,base_ids):
            raise RuntimeError(f'Probe catalog order differs: {key}')
        print(f'[PROBES] {key}: {arr.shape[0]} levels x {arr.shape[1]} probes',flush=True)
    output=[]
    for study,keys in [('Spatial T2',('FEM2','FEM5','FEM7')),
                   ('Temporal M1',('FEM1','FEM2','FEM3')),
                   ('Temporal M2',('FEM4','FEM5','FEM6'))]:
        a,b,c=keys;times=runs[a].times;weights=time_weights(times)
        A=data[a];B=data[b][[runs[b].time_index(x) for x in times]]
        C=data[c][[runs[c].time_index(x) for x in times]]
        for group in ('all',)+CATEGORIES:
            mask=np.ones(len(base_ids),dtype=bool) if group=='all' else (catalog.category.to_numpy()==group)
            # Time-integrated probe errors normalized by the reference temperature rise.
            E1=A[:,mask]-B[:,mask];E2=B[:,mask]-C[:,mask];ref=C[:,mask]-AMBIENT_K
            u=float(np.einsum('i,ij,ij->',weights,E1,E1))
            v=float(np.einsum('i,ij,ij->',weights,E2,E2))
            dot=float(np.einsum('i,ij,ij->',weights,E1,E2))
            d=float(np.einsum('i,ij,ij->',weights,ref,ref))
            output.append(dict(study=study,region=group,nprobe=int(mask.sum()),
                               RMS_rel_coarse_mid_pct=100*math.sqrt(u/max(d,1e-300)),
                               RMS_rel_mid_fine_pct=100*math.sqrt(v/max(d,1e-300)),
                               signed_correction_cosine=dot/math.sqrt(max(u*v,1e-300)),
                               max_abs_mid_fine_K=float(np.max(abs(E2)))))
    pd.DataFrame(output).to_csv(out/'probe_convergence.csv',index=False,float_format='%.11g')
    # Compare probe CSV temperatures against the reference FEM7 nodal fields.
    coords=catalog[['x_m','y_m','z_m']].to_numpy(float)
    i7=runs['FEM7'].indices_for_coordinates(coords)
    rows=[]
    for t in (0.,.5,2.5,4.5,8.5,12.):
        hdf=runs['FEM7'].read(t)[i7]
        csv=data['FEM7'][runs['FEM7'].time_index(t)]
        e=hdf-csv
        rows.append(dict(time_s=t,probes=len(hdf),max_abs_HDF5_minus_CSV_K=float(np.max(abs(e))),
                         RMSE_HDF5_minus_CSV_K=float(np.sqrt(np.mean(e*e)))))
    integrity=pd.DataFrame(rows)
    integrity.to_csv(out/'probe_HDF5_integrity.csv',index=False,float_format='%.11g')
    if integrity.max_abs_HDF5_minus_CSV_K.max()>1e-5:
        raise RuntimeError('Probe CSVs and FEM7 HDF5 fields disagree; investigate BEFORE interpretation')
    # Extract temperature histories along the top surface centerline.
    plotrows=[]
    probe_xyz=coords*1000.
    for (x,y,z) in PROBE_PLOT_MM:
        j=np.flatnonzero(np.max(abs(probe_xyz-[x,y,z]),axis=1)<1e-5)
        if len(j)!=1:
            raise RuntimeError(f'Missing expected top probe ({x},{y},{z}) mm')
        jj=int(j[0]);pid=str(base_ids[jj])
        for key in ('FEM2','FEM5','FEM7'):
            for t,T in zip(runs[key].times,data[key][:,jj]):
                plotrows.append(dict(probe_id=pid,x_mm=x,y_mm=y,z_mm=z,run=key,time_s=t,T_K=float(T)))
    pd.DataFrame(plotrows).to_csv(out/'centerline_probes.csv',index=False)
    # Optional temperature histories at user-specified coordinates.
    if extra_probes is not None:
        extra=pd.read_csv(extra_probes)
        need={'probe_id','x_m','y_m','z_m'}
        if not need.issubset(extra.columns):
            raise ValueError(f'--extra-probes CSV must contain {sorted(need)}')
        xyz=extra[['x_m','y_m','z_m']].to_numpy(dtype=float)
        # Use P1 interpolation for coordinates between mesh vertices.
        tet=runs['FEM7'].connectivity()
        interpolation=[locate_point_barycentric(runs['FEM7'],p,tet) for p in xyz]
        new=[]
        for t in runs['FEM7'].times:
            field=runs['FEM7'].read(t)
            vals=[float(np.dot(field[ids],weights)) for ids,weights in interpolation]
            for pid, val in zip(extra.probe_id,vals):
                new.append(dict(probe_id=pid,time_s=t,T_K=val))
        pd.DataFrame(new).to_csv(out/'additional_requested_probes.csv',index=False)
    print(f'[PROBES] all {len(base_ids):,} FEM7 CSV-to-HDF5 readbacks passed.',flush=True)

## 10. Main postprocessing routine
def main():
    ap=argparse.ArgumentParser(description='Offline thermal FEM convergence postprocessing')
    ap.add_argument('--base',type=Path,default=Path.cwd(), help='Directory containing FEM1-FEM7 and FEM2_Q8 results')
    ap.add_argument('--out',type=Path,default=Path('postprocessing'))
    ap.add_argument('--skip-probes',action='store_true')
    ap.add_argument('--extra-probes',type=Path,help='Optional CSV of additional physical probe positions (meters); interpolates using saved tetrahedra')
    args=ap.parse_args();root=args.base.resolve();out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    print(f'[START] Offline verification in {root}',flush=True)
    runs={}
    try:
        for key in RUN_DIRS:
            runs[key]=FEMRun(key,root)
        diags={key:read_diagnostics(r) for key,r in runs.items()}
        summary=global_summary(runs,diags,out)
        rich=scalar_convergence(runs,diags,summary,out)
        enthalpy_diagnostics(runs,diags,out)
        full,fixed=spatial_field(runs)
        for a,b,c,mesh in (('FEM1','FEM2','FEM3','M1'),('FEM4','FEM5','FEM6','M2')):
            row,rr=temporal_field(runs,a,b,c,mesh)
            full.append(row);fixed.extend(rr)
        pd.DataFrame(full).to_csv(out/'field_spacetime.csv',index=False,float_format='%.11g')
        pd.DataFrame(fixed).to_csv(out/'field_fixed_times.csv',index=False,float_format='%.11g')
        gradient_norms_at_selected_times(runs,out)
        if not args.skip_probes:
            probes(runs,out,args.extra_probes)
        print('\n[SUMMARY] Spatial scan-mean GCI:')
        print(pd.DataFrame(rich).iloc[:1].to_string(index=False))
        print('\n[SUMMARY] Space-time field differences:')
        print(pd.DataFrame(full)[['study','kind','rel_L2_mid_minus_fine_pct','correction_cosine']].to_string(index=False))
        print(f'\n[DONE] CSVs and notes: {out}')
    finally:
        for r in runs.values(): r.close()

if __name__=='__main__':
    main()
