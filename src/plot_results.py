"""Render publication figures from the saved CSVs (no field integrals rerun)."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data';FIG=ROOT/'figures'

def load(name):
    return np.genfromtxt(DATA/(name+'.csv'),delimiter=',',names=True)
def save(name,fig):
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(FIG/(name+'.png'),bbox_inches='tight',dpi=200)
    plt.close(fig)
def axes(size=(3.7,2.7)):
    fig,ax=plt.subplots(figsize=size);ax.spines[['top','right']].set_visible(False);return fig,ax

def main():
    plt.rcParams.update({'font.size':9,'axes.labelsize':9,'legend.fontsize':7.5,
                         'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'ps.fonttype':42})
    r=load('monochromatic_spectra');fig,ax=axes()
    for om,sty in [(0,'-'),(1.25,'--'),(2.5,'-.')]:
        a=r[r['Omega_T']==om];ax.plot(a['omega_T'],a['R'],ls=sty,label=rf'$\Omega T={om:g}$')
    ax.axhline(0,ls=':',lw=.6);ax.set(xlabel=r'$\omega_g T$',ylabel=r'$\mathcal{R}_W$',xlim=(0,16));ax.legend()
    save('fig02_spectrum',fig)
    a=r[r['Omega_T']==1.25];fig,ax=axes((3.8,2.8))
    for k,l,sty in [('H_part',r'$\Lambda$ derivatives','-'),('S_part',r'$S$ derivatives','--'),('mean_part','Midpoint phase','-.')]:
        ax.plot(a['omega_T'],2*a[k]/a['C0'],ls=sty,label=l)
    ax.plot(a['omega_T'],a['R'],ls=':',lw=1.7,label='Sum');ax.legend(ncol=2)
    ax.set(xlabel=r'$\omega_g T$',ylabel=r'Contribution to $\mathcal{R}_W$',xlim=(0,10));save('figA01_derivatives',fig)
    fig,ax=axes()
    ax.plot(a['omega_T'],2*a['sum_part']/a['C0'],label='Sum-frequency term')
    ax.plot(a['omega_T'],2*a['difference_part']/a['C0'],ls='--',label='Difference-frequency term')
    ax.plot(a['omega_T'],a['R'],ls=':',lw=1.7,label='Total');ax.legend()
    ax.axvline(2.5,ls=':',lw=.6);ax.set(xlabel=r'$\omega_g T$',ylabel=r'Contribution to $\mathcal{R}_W$',xlim=(0,10));save('figA02_channels',fig)
    a=load('phase_map');w=np.unique(a['omega_T']);p=np.unique(a['phase_pi'])
    fig,ax=axes((4.0,2.85));im=ax.pcolormesh(w,p,a['R'].reshape(len(p),len(w)),shading='auto',rasterized=True)
    fig.colorbar(im,ax=ax,label=r'$\mathcal{R}_W$');ax.set(xlabel=r'$\omega_g T$',ylabel=r'$\alpha/\pi$');save('fig03_phase_map',fig)
    a=load('fixed_energy_control_scan');fig,ax=axes()
    ax.semilogy(a['Omega_T'],abs(a['R']/a['R'][0]),label='Fractional work slope')
    ax.semilogy(a['Omega_T'],abs(a['W1']/a['W1'][0]),ls='--',label='Absolute work slope');ax.legend(loc='lower left')
    ax.set(xlabel=r'$\Omega T$',ylabel=r'Magnitude / $\Omega=0$ value',xlim=(0,4));save('fig05_fixed_energy',fig)
    fig,ax=axes();ax.semilogy(a['Omega_T'],a['W0'],label=r'$W_{B,0}T$')
    ax.semilogy(a['Omega_T'],abs(a['W1']),ls='--',label=r'$|W_{B,1}|T$');ax.legend()
    ax.set(xlabel=r'$\Omega T$',ylabel='Dimensionless energy or work slope',xlim=(0,4));save('figA03_absolute_energy',fig)
    a=load('burst_distance');fig,ax=axes()
    for k,lab,sty in [('R',r'$|\mathcal{R}_W|$','-'),('W1',r'$|W_{B,1}|$','--'),('W0',r'$W_{B,0}$','-.')]:
        ax.loglog(a['D_T'],abs(a[k]/a[k][0]),ls=sty,label=lab)
    ax.legend(loc='lower left');ax.set(xlabel=r'$D/T$, with $\tau=2D$',ylabel=r'Magnitude / $D=3T$ value');save('fig06_burst_distance',fig)
    a=load('short_pulse_limit');fig,ax=axes()
    ax.plot(a['T_D'],a['R'],label='Finite pulse');ax.axhline(a['R_kernel_limit'][0],ls='--',label='Kernel limit')
    ax.legend();ax.set(xlabel=r'$T/D$ at fixed $D,\tau,\omega_g,\Omega$',ylabel=r'$\mathcal{R}_W$');save('figA04_short_pulse',fig)
    a=load('high_frequency');fig,ax=axes()
    ax.semilogy(a['omega_T'],np.maximum(abs(a['C1'])/max(abs(a['C1'])),1e-16))
    ax.set(xlabel=r'$\omega_g T$',ylabel=r'$|C_1|/\max|C_1|$',ylim=(1e-9,2),xlim=(0,100));save('figA05_high_frequency',fig)
    a=load('spatial_regulator');fig,ax=axes()
    for key,label in [('V',r'$V_0$'),('Xi',r'$\Xi_0$'),('K',r'$K_0$')]:
        ax.plot(a['ell_T'],a[key]/a[key][0],marker='o',markersize=3,label=label)
    ax.legend();ax.set(xlabel=r'$\ell/T$',ylabel=r'Coefficient / $\ell=0$ value',ylim=(0,1.08));save('figA06_spatial_limit',fig)
    a=load('zero_area_timing');ink,alice,bob,wave,muted='#1E3348','#087F8C','#B96722','#6953A5','#596977'
    fig,(ka,kb)=plt.subplots(1,2,figsize=(6.5,2.9))
    for ax in (ka,kb):
        ax.spines[['top','right']].set_visible(False);ax.set_xlim(-2.5,8.5)
        ax.axvspan(-1,1,color=alice,alpha=.1,lw=0);ax.axvspan(5,7,color=bob,alpha=.1,lw=0)
        ax.axhline(0,color=muted,ls=':',lw=.8)
    ka.plot(a['u_T'],a['K_ratio'],color=wave,lw=1.6);ka.plot([1,5],[1,1],color=ink,ls=':',lw=1.)
    ka.text(0,1.22,'Alice',color=alice,ha='center',va='center',fontsize=8);ka.text(6,1.22,'Bob',color=bob,ha='center',va='center',fontsize=8)
    ka.text(3,1.12,'constant gap',color=ink,ha='center',va='center',fontsize=8)
    ka.set(xlabel=r'Retarded time $u/T$',ylabel=r'$\mathscr{K}_+(u)/\mathscr{K}_+^{\mathrm{gap}}$',ylim=(-.33,1.33),yticks=np.arange(-.2,1.21,.2))
    ka.set_title('(a) Temporal response kernel',color=ink,fontsize=9.5,loc='left')
    kb.axvspan(2,4,color=wave,alpha=.1,lw=0);kb.plot(a['u_T'],a['R'],color=wave,lw=1.6)
    for uc,color,lab,dy in [(.5,alice,'A',-1),(3.,ink,'gap',1),(5.5,bob,'B',1)]:
        r=float(a['R'][np.argmin(abs(a['u_T']-uc))]);kb.plot(uc,r,'o',color=color,ms=4.5,zorder=3)
        kb.text(uc,r+.085*dy,lab,color=color,ha='center',va='center',fontsize=8)
    kb.text(3,-.29,'whole pulse in gap',color=ink,ha='center',va='center',fontsize=8);m=1.32*max(abs(a['R']))
    kb.set(xlabel=r'Bipolar-pulse center $u_c/T$',ylabel=r'$\mathcal{R}_W$',ylim=(-m,m))
    kb.set_title('(b) Translated zero-area pulse',color=ink,fontsize=9.5,loc='left');fig.tight_layout();save('fig_zero_area_timing',fig)
    print('Rendered 11 numerical figures from saved data.')
if __name__=='__main__':main()
