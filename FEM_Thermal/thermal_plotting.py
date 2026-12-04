"""
Visualization of thermal FEM results.

Generates 3D temperature snapshots, spatial and temporal convergence
plots, and temperature histories at selected probe locations.

All figures are generated from saved simulation results.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, cm
from thermal_io import FEMRun

## 1. Plotting settings
TIMES = (0.5, 1.5, 2.5, 3.5, 4.5)
VMIN = 298.0  # K
VMAX = 1700.0  # K
DPI = 600

def configure_style():
    plt.rcParams.update({
        'font.family':'DejaVu Serif','font.size':10,
        'axes.labelsize':10,'axes.titlesize':12,
        'xtick.labelsize':8,'ytick.labelsize':8,
        'figure.facecolor':'white',
        'savefig.facecolor':'white'
    })

## 2. Three-dimensional temperature snapshots
def plot_3d_snapshots(run,out,cmapname='turbo'):
    nx,ny,nz=map(int,run.dims)
    xyz=run.xyz
    # Map saved mesh vertices to structured grid indices.
    ijk=np.rint(xyz*run.dims/run.extents).astype(int)
    position=np.full((nx+1,ny+1,nz+1),-1,dtype=np.int32)
    position[ijk[:,0],ijk[:,1],ijk[:,2]]=np.arange(len(xyz),dtype=np.int32)
    if np.any(position<0):
        raise RuntimeError('Incomplete structured vertex indexing for figure')
    # Convert spatial coordinates from meters to millimeters.
    x=np.linspace(0.,run.extents[0]*1e3,nx+1)
    y=np.linspace(0.,run.extents[1]*1e3,ny+1)
    z=np.linspace(0.,run.extents[2]*1e3,nz+1)

    itop=position[:,:,nz]  # Top surface
    ifront=position[:,0,:]  # Front surface
    iend=position[0,:,:]  # End surface

    Xt,Yt=np.meshgrid(x,y,indexing='ij'); Zt=np.full_like(Xt,z[-1])
    Xf,Zf=np.meshgrid(x,z,indexing='ij'); Yf=np.zeros_like(Xf)
    Ye,Ze=np.meshgrid(y,z,indexing='ij'); Xe=np.zeros_like(Ye)

    cmap=plt.get_cmap(cmapname)
    norm=colors.Normalize(VMIN,VMAX,clip=True)
    fig=plt.figure(figsize=(30.0,5.95))
    axes=[fig.add_subplot(1,5,i+1,projection='3d') for i in range(5)]
    snap=[]
    for ax,t in zip(axes,TIMES):
        T=run.read(t)
        snap.append({'time_s':t,'Tmin_K':float(T.min()),'Tmax_K':float(T.max()),
                     'top_Tmax_K':float(T[itop].max())})
        for xx,yy,zz,inds in ((Xt,Yt,Zt,itop),(Xf,Yf,Zf,ifront),(Xe,Ye,Ze,iend)):
            surface=ax.plot_surface(xx,yy,zz,facecolors=cmap(norm(T[inds])),
                                    rstride=1,cstride=1,linewidth=0,
                                    antialiased=False,shade=False,edgecolor='none')
            surface.set_rasterized(True)
        # Exaggerate the transverse dimensions for visual clarity.
        ax.set_box_aspect((40,18,8),zoom=0.99)
        ax.view_init(elev=27,azim=-120)
        ax.set_proj_type('ortho')
        ax.set_xlim(0,40);ax.set_ylim(0,8);ax.set_zlim(0,4)
        ax.set_xticks([0,20,40]);ax.set_yticks([0,8]);ax.set_zticks([0,4])
        ax.set_xlabel('X (mm)',labelpad=1)
        ax.set_ylabel('Y (mm)',labelpad=1)
        ax.set_zlabel('Z (mm)',labelpad=1)
        ax.set_title(rf'$t={t:g}\,\mathrm{{s}}$',pad=0,fontsize=14)
        ax.tick_params(pad=-1,labelsize=8)
        ax.grid(False)
        ax.set_facecolor('white')
        for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
            axis.pane.fill=False
            axis.pane.set_edgecolor((1,1,1,0))
            # Keep thin axis ticks; remove the default gray box frame.
            try: axis.line.set_color((0.30,0.30,0.30,0.5))
            except AttributeError: pass
        print(f'[3D] {run.key}, t={t:g} s, Tmax={T.max():.6f} K',flush=True)

    fig.subplots_adjust(left=.008,right=.921,top=.89,bottom=.075,wspace=.055)
    cax=fig.add_axes([.948,.20,.012,.64])
    cb=fig.colorbar(cm.ScalarMappable(norm=norm,cmap=cmap),cax=cax)
    cb.set_label('Temperature (K)',fontsize=12,labelpad=6)
    cb.set_ticks([300,500,700,900,1100,1300,1500,1700])
    cb.ax.tick_params(labelsize=9)
    p=out/f'{run.key}_temperature_snapshots.png'
    fig.savefig(p,dpi=DPI,facecolor='white',pad_inches=.1,bbox_inches='tight')
    print(f'[SAVE] {p}',flush=True)
    plt.close(fig)
    pd.DataFrame(snap).to_csv(out/f'{run.key}_snapshot_temperature_values.csv',index=False)

## 3. Spatial and temporal convergence plots
def convergence_figures(data_dir, out):
    summary_path=data_dir/'run_summary.csv'
    rich_path=data_dir/'peak_Richardson_GCI.csv'
    fields_path=data_dir/'field_spacetime.csv'
    if not all(p.exists() for p in (summary_path,rich_path,fields_path)):
        print('[PLOTS] Skipping convergence figures (analysis CSVs not yet generated).',flush=True)
        return
    s=pd.read_csv(summary_path).set_index('run')
    rich=pd.read_csv(rich_path)
    f=pd.read_csv(fields_path)

    fig,axs=plt.subplots(1,2,figsize=(10.6,3.7),layout='constrained')
    dx=np.array([.5,.25,.125]) # M1/M2/M3 spacing in x, mm (x 40mm / nx)
    avg=np.array([s.loc[k,'scan_peak_arithmetic_mean_1to3_K'] for k in ('FEM2','FEM5','FEM7')])
    axs[0].plot(dx,avg,'o-',color='#165e83',lw=1.7,markersize=6,label='Scan-averaged $T_{max}$')
    extrap=float(rich.loc[rich.metric.str.startswith('Spatial'),'extrapolated_continuum_scalar'].iloc[0])
    if np.isfinite(extrap):
        axs[0].axhline(extrap,ls='--',lw=1,color='#99582a',label='Richardson extrapolation')
    axs[0].invert_xaxis();axs[0].set_xlabel('Spatial grid spacing $h_x$ (mm)')
    axs[0].set_ylabel('Mean peak temperature (K)')
    axs[0].set_title('Spatial refinement (T2)')
    axs[0].grid(alpha=.2);axs[0].legend(fontsize=8)

    # Heating time increments in seconds.
    dt=np.array([.025,.0125,.00625])

    for name,color in [('M1','#7a5195'),('M2','#165e83')]:
        # Peak temperatures at the common time t = 1.25 s.
        row=rich.loc[rich.metric.str.startswith(
            f'Temporal aligned peak at 1.25s, {name}:')]

        if len(row)!=1:
            raise RuntimeError(f'Missing or duplicate temporal convergence data for {name}')

        temp=row[['coarse','medium','fine']].to_numpy(dtype=float)[0]
        axs[1].plot(dt,temp,'o-',lw=1.7,markersize=6,color=color,label=name)
    axs[1].invert_xaxis();axs[1].set_xlabel(r'Heating time step $\Delta t$ (s)')
    axs[1].set_ylabel('Maximum temperature at $t=1.25$ s (K)')
    axs[1].set_title('Temporal refinement at aligned beam position')
    axs[1].grid(alpha=.2);axs[1].legend(fontsize=8)
    fig.savefig(out/'FEM_peak_refinement.png',dpi=DPI,bbox_inches='tight')
    plt.close(fig)
    # Relative space-time L2 differences between refined FEM solutions.
    fig,ax=plt.subplots(figsize=(8,3.7),layout='constrained')
    names=['Spatial M1/M2/M3 at T2','Spatial M2/M3 at T2','Temporal M1 T1/T2/T3','Temporal M2 T1/T2/T3']
    pick=[]
    for name in names:
        ss=f[(f.study==name)&(f.kind=='entire volume, 0-12s')]
        if len(ss)!=1: raise RuntimeError(f'Missing or duplicate space-time norm {name}')
        pick.append(float(ss.rel_L2_mid_minus_fine_pct.iloc[0]))
    labs=['M2-M3 on M1','M2-M3 on M2','T2-T3 (M1)','T2-T3 (M2)']
    bars=ax.bar(labs,pick,color=['#375e97','#375e97','#9c755f',"#a06542"],width=.68)
    ax.bar_label(bars,fmt='%.3g%%',padding=3,fontsize=9)
    ax.set_ylabel('Relative space-time $L^2$ difference (%)')
    ax.set_title('Differences between refined FEM solutions')
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    ax.set_ylim(0,max(pick)*1.22 if max(pick)>0 else 1)
    fig.savefig(out/'FEM_space_time_convergence.png',dpi=DPI,bbox_inches='tight')
    plt.close(fig)

    # Temperature histories at selected top surface probes.
    probes=data_dir/'centerline_probes.csv'
    if probes.exists():
        df=pd.read_csv(probes)
        fig,axs=plt.subplots(1,3,figsize=(11.6,3.45),sharey=True,layout='constrained')
        for ax,x in zip(axs,(10,20,30)):
            dd=df.loc[np.isclose(df.x_mm,x,atol=1e-8)]
            for key,col,ls in [('FEM2','#9467bd',':'),('FEM5','#f28e2b','--'),('FEM7','#18678a','-')]:
                d=dd.loc[dd.run==key]
                ax.plot(d.time_s,d.T_K,color=col,ls=ls,lw=1.6,label=key)
            ax.axvline(3,color='gray',lw=1,alpha=.5)
            ax.set_xlabel('Time (s)')
            ax.set_title(f'Top centerline, x={x:g} mm')
            ax.grid(alpha=.17)
        axs[0].set_ylabel('Temperature (K)')
        axs[-1].legend(fontsize=8,loc='upper right')
        fig.savefig(out/'FEM_probe_temperature_histories.png',dpi=DPI,bbox_inches='tight')
        plt.close(fig)
    print('[PLOTS] Peak, field-norm, and available probe-history figures saved.',flush=True)


## 4. Main plotting routine
def main():
    pa=argparse.ArgumentParser(description='Visualization of thermal FEM results')
    pa.add_argument('--base',type=Path,default=Path.cwd(),
                    help='Directory containing FEM simulation results')
    pa.add_argument('--data-dir',type=Path,
                    default=Path(__file__).resolve().parent/'postprocessing',
                    help='Directory containing convergence CSV files')
    pa.add_argument('--out',type=Path,default=Path('figures'))
    pa.add_argument('--cmap',default='turbo')
    pa.add_argument('--no-snapshots',action='store_true')
    pa.add_argument('--no-convergence-plots',action='store_true')

    a=pa.parse_args()
    root=a.base.resolve()
    data_dir=a.data_dir.resolve()
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=True)

    configure_style()

    if not a.no_snapshots:
        run=FEMRun('FEM7',root)
        try:
            plot_3d_snapshots(run,out,a.cmap)
        finally:
            run.close()

    if not a.no_convergence_plots:
        convergence_figures(data_dir,out)

    print(f'Figure outputs saved in {out}',flush=True)

if __name__=='__main__':
    main()