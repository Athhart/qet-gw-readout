"""Regenerate every quantitative figure and CSV used in the revised paper."""
from pathlib import Path
import json,csv,sys,time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from qetgw import *
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'; FIG=ROOT/'figures'; RESULTS=ROOT/'results'
for d in [DATA,FIG,RESULTS]:d.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.labelsize':10,'legend.fontsize':8,
                     'xtick.labelsize':9,'ytick.labelsize':9,'pdf.fonttype':42,
                     'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})

def savefig(name,fig):
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(FIG/(name+'.png'),dpi=190,bbox_inches='tight')
    plt.close(fig)
def csvout(name,rows):
    with open(DATA/(name+'.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('Wrote',name,flush=True)

def main():
    start=time.time(); EA=.1; g=Geometry(D=3)
    Omset=[0.,1.25,2.5]
    ws=np.linspace(0,16,401)
    spectra=[]; allcurves={}
    for Om in Omset:
        A=Pulse(Omega=Om);B=Pulse(Omega=Om,center=6.)
        integ=CrossIntegral(A,B,g,n=220)
        rows=[]
        for om in ws:
            v=integ.evaluate(float(om)); work=work_values(v['C0'],v['C1'],A,B,EA=EA,c0_abs_sum=integ.c0_abs_sum)
            row={'omega_T':om,'Omega_T':Om,'D_T':3.,'delay_T':6.,'phase':0.,'EA_T':EA,
                 **v,**{k:work[k] for k in ['W0','W1','eta0','eta1','beta0','lambda_A','V','K','Xi']}}
            spectra.append(row);rows.append(row)
        allcurves[Om]=rows
    csvout('monochromatic_spectra',spectra)
    fig,ax=plt.subplots(figsize=(5.4,3.5))
    for i,Om in enumerate(Omset):
        ax.plot(ws,[r['R'] for r in allcurves[Om]],ls=['-','--','-.'][i],label=rf'$\Omega T={Om:g}$')
    ax.axhline(0,lw=.7,ls=':');ax.set(xlabel=r'GW frequency $\omega_g T$',ylabel=r'Work response $\mathcal{R}_W=\partial_{h_0}\ln W_B|_0$')
    ax.legend(loc='upper right'); ax.set_xlim(0,16)
    ax.text(.98,.04,r'$D/T=3,\ \tau/T=6,\ \alpha=0$',transform=ax.transAxes,ha='right',fontsize=8)
    savefig('fig02_spectrum',fig)

    # Resolved terms and spectral channels share the *same* total C0.
    sel=allcurves[1.25]
    fig,ax=plt.subplots(figsize=(5.4,3.4))
    for k,lab,sty in [('H_part',r'$\Lambda$ derivatives','-'),('S_part',r'$S$ derivatives','--'),('mean_part','Midpoint-phase derivative','-.')]:
        ax.plot(ws,[2*r[k]/r['C0'] for r in sel],ls=sty,label=lab)
    ax.plot(ws,[r['R'] for r in sel],lw=1.8,ls=':',label='Sum')
    ax.set(xlabel=r'$\omega_g T$',ylabel=r'Contribution to $\mathcal{R}_W$',xlim=(0,10));ax.legend(ncol=2)
    savefig('figA01_derivatives',fig)
    fig,ax=plt.subplots(figsize=(5.4,3.4))
    ax.plot(ws,[2*r['sum_part']/r['C0'] for r in sel],label='Sum-frequency term')
    ax.plot(ws,[2*r['difference_part']/r['C0'] for r in sel],ls='--',label='Difference-frequency term')
    ax.plot(ws,[r['R'] for r in sel],ls=':',lw=1.8,label='Total')
    ax.axvline(2.5,ls=':',lw=.7);ax.set(xlabel=r'$\omega_g T$',ylabel=r'Contribution to $\mathcal{R}_W$',xlim=(0,10));ax.legend()
    savefig('figA02_channels',fig)

    # Phase map calculated from two independent phase quadratures.
    A=Pulse(Omega=1.25);B=Pulse(Omega=1.25,center=6)
    ci=CrossIntegral(A,B,g,n=200); wf=np.linspace(0,10,251); ph=np.linspace(-np.pi,np.pi,181)
    rc=np.array([ci.evaluate(float(x),0)['R'] for x in wf]);rs=np.array([ci.evaluate(float(x),np.pi/2)['R'] for x in wf])
    mapR=np.cos(ph[:,None])*rc+np.sin(ph[:,None])*rs
    rows=[dict(omega_T=float(wf[j]),phase_pi=float(ph[i]/np.pi),R=float(mapR[i,j])) for i in range(len(ph)) for j in range(len(wf))]
    csvout('phase_map',rows)
    fig,ax=plt.subplots(figsize=(5.4,3.5))
    im=ax.pcolormesh(wf,ph/np.pi,mapR,shading='auto');fig.colorbar(im,ax=ax,label=r'$\mathcal{R}_W$')
    ax.set(xlabel=r'$\omega_g T$',ylabel=r'GW phase $\alpha/\pi$')
    savefig('fig03_phase_map',fig)

    # A waveform confined between A and B: no local strain during either pulse.
    t=np.linspace(-1.5,7.5,1801)
    qa=Pulse().evaluate(t)[0];qb=Pulse(center=6).evaluate(t)[0];wave=bump(t-3)[0]
    csvout('intervening_wave_profiles',[dict(t_T=a,qA=b,qB=c,g_wave=d) for a,b,c,d in zip(t,qa,qb,wave)])

    # Timing of a zero-area pulse: kernel of Eq. (B3) and the translated bipolar waveform of Eq. (44).
    A=Pulse();B=Pulse(center=6.);u=np.linspace(-2.5,8.5,441)
    K=response_kernel(A,B,g,u);Kgap=float(response_kernel(A,B,g,[3.])[0])
    ci=CrossIntegral(A,B,g,n=240);tr=[ci.waveform(bipolar_primitive(float(c))) for c in u]
    csvout('zero_area_timing',[dict(u_T=a,K=b,K_gap=Kgap,K_ratio=b/Kgap,C0=r['C0'],C1=r['C1'],R=r['R'])
                               for a,b,r in zip(u,K,tr)])

    # Resource matched comparison. No constant prefactor is assumed when Omega changes.
    rows=[]
    for Om in np.linspace(0,4,101):
        A=Pulse(Omega=float(Om));B=Pulse(Omega=float(Om),center=6)
        ci=CrossIntegral(A,B,g,n=180);v=ci.evaluate(2.)
        work=work_values(v['C0'],v['C1'],A,B,EA=EA,c0_abs_sum=ci.c0_abs_sum)
        rows.append({'Omega_T':Om,'omega_T':2.,'D_T':3.,'delay_T':6.,**v,**work})
    csvout('fixed_energy_control_scan',rows)
    x=np.array([r['Omega_T'] for r in rows])
    fig,ax=plt.subplots(figsize=(5.3,3.4))
    ax.semilogy(x,abs(np.array([r['R'] for r in rows])/rows[0]['R']),label=r'Fractional work slope $|\mathcal{R}_W|$')
    ax.semilogy(x,abs(np.array([r['W1'] for r in rows])/rows[0]['W1']),ls='--',label=r'Absolute work slope $|\partial_{h_0}W_B|$')
    ax.set(xlabel=r'Control frequency $\Omega T$',ylabel=r'Magnitude / value at $\Omega=0$',xlim=(0,4))
    ax.legend(loc='lower left');ax.text(.96,.95,r'$E_A T=0.1,\ \omega_gT=2$',ha='right',va='top',transform=ax.transAxes,fontsize=8)
    savefig('fig05_fixed_energy',fig)
    fig,ax=plt.subplots(figsize=(5.3,3.4))
    ax.semilogy(x,[r['W0'] for r in rows],label=r'$W_{B,0}T$')
    ax.semilogy(x,[abs(r['W1']) for r in rows],ls='--',label=r'$|\partial_{h_0}W_B|_0 T$')
    ax.set(xlabel=r'$\Omega T$',ylabel='Dimensionless energy or work slope',xlim=(0,4));ax.legend()
    savefig('figA03_absolute_energy',fig)

    # Isolated-burst distance scaling with a causal delay tau=2D.
    rows=[]; area=bump_norm()
    for D in np.geomspace(3,36,100):
        A=Pulse();B=Pulse(center=2*D);geo=Geometry(D=float(D))
        ci=CrossIntegral(A,B,geo,n=180);v=ci.burst(area)
        work=work_values(v['C0'],v['C1'],A,B,EA=EA,c0_abs_sum=ci.c0_abs_sum)
        kappa=2.
        c0as=(1+3*kappa**2)/(2*np.pi**2*(kappa**2-1)**3)*D**-4
        c1as=area*(1-4*kappa**2+15*kappa**4)/(2*np.pi**2*kappa**3*(kappa**2-1)**4)*D**-5
        rows.append({'D_T':D,'delay_T':2*D,'area_T':area,**v,**work,'C0_asymptote':c0as,'C1_asymptote':c1as,'R_asymptote':2*c1as/c0as})
    csvout('burst_distance',rows)
    Ds=np.array([r['D_T'] for r in rows])
    fig,ax=plt.subplots(figsize=(5.3,3.4))
    ax.loglog(Ds,[abs(r['R'])/abs(rows[0]['R']) for r in rows],label=r'$|\mathcal{R}_W|$')
    ax.loglog(Ds,[abs(r['W1'])/abs(rows[0]['W1']) for r in rows],ls='--',label=r'$|\partial_{h_0}W_B|$')
    ax.loglog(Ds,[r['W0']/rows[0]['W0'] for r in rows],ls='-.',label=r'$W_{B,0}$')
    ax.set(xlabel=r'$D/T$, with $\tau=2D$',ylabel=r'Magnitude / value at $D=3T$')
    ax.legend(loc='lower left');ax.text(.97,.94,r'Asymptotes: $D^{-1}, D^{-9}, D^{-8}$',transform=ax.transAxes,ha='right',fontsize=8)
    savefig('fig06_burst_distance',fig)

    # Instantaneous *cross-kernel* limit, not a double pointlike energy protocol.
    rows=[];D=3.;tau=6.;Om=1.25;wg=2.
    W0,W1,G0,parts=kernels(0.,tau,Geometry(D=D),wg)
    Rinst=float(2*parts.sum()/G0)
    for T in np.geomspace(.025,1.,80):
        A=Pulse(T=float(T),Omega=Om);B=Pulse(T=float(T),Omega=Om,center=tau)
        v=CrossIntegral(A,B,Geometry(D=D),n=180).evaluate(wg)
        rows.append(dict(T_D=T/D,omega_T=wg*T,Omega_T=Om*T,R=v['R'],R_kernel_limit=Rinst))
    csvout('short_pulse_limit',rows)
    fig,ax=plt.subplots(figsize=(5.3,3.3))
    ax.plot([r['T_D'] for r in rows],[r['R'] for r in rows],label='Finite pulse')
    ax.axhline(Rinst,ls='--',label='Instantaneous cross-kernel ratio')
    ax.set(xlabel=r'$T/D$ at fixed $D,\tau,\omega_g,\Omega$',ylabel=r'$\mathcal{R}_W$');ax.legend()
    savefig('figA04_short_pulse',fig)

    # High-frequency decay measured in absolute units (no small denominator).
    A=Pulse(Omega=1.25);B=Pulse(Omega=1.25,center=6);ci=CrossIntegral(A,B,g,n=260)
    ww=np.linspace(0,100,1001); high=[]
    for om in ww:
        v=ci.evaluate(float(om));high.append(dict(omega_T=om,C1=v['C1'],C1_ibp=v['C1_ibp']))
    csvout('high_frequency',high)
    arr=np.abs([r['C1'] for r in high]);fig,ax=plt.subplots(figsize=(5.3,3.3))
    ax.semilogy(ww,np.maximum(arr/arr.max(),1e-16))
    ax.set(xlabel=r'$\omega_gT$ at fixed $D/T,\tau/T,\Omega T$',ylabel=r'$|C_1|/\max |C_1|$',ylim=(1e-9,2),xlim=(0,100))
    savefig('figA05_high_frequency',fig)

    # Spatial regulator convergence, validating the finite-time point limit.
    regs=[]
    for ell in [0.,.01,.02,.05,.1,.2,.3]:
        lc=local_spatial_regulator(Omega=1.25,ell=ell,kmax_scaled=240,nk=9601)
        regs.append(dict(ell_T=ell,**lc))
    csvout('spatial_regulator',regs)
    fig,ax=plt.subplots(figsize=(5.3,3.3))
    for name in ['V','Xi','K']:
        ax.plot([r['ell_T'] for r in regs],[r[name]/regs[0][name] for r in regs],marker='o',label=name)
    ax.set(xlabel=r'Compact spatial radius $\ell/T$',ylabel=r'Coefficient / point-limit value',ylim=(0,1.08));ax.legend()
    savefig('figA06_spatial_limit',fig)

    # Summary is generated from the data, not manually typed values.
    ci=CrossIntegral(Pulse(),Pulse(center=6),g,n=240);burst=ci.burst(area)
    bw=work_values(burst['C0'],burst['C1'],Pulse(),Pulse(center=6),EA=EA,c0_abs_sum=ci.c0_abs_sum)
    summary={'runtime_seconds':time.time()-start,'point_limit':True,'max_QET_strain_order':1,
             'default':{'T':1,'D':3,'tau':6,'EA':EA,'null_margin':1},
             'local_Omega0':local_coefficients(),'local_Omega125':local_coefficients(Omega=1.25),
             'burst_area':area,'burst_Omega0':{**burst,**bw}}
    # Re-read the resource endpoints rather than relying on a later loop's rows.
    with open(DATA/'fixed_energy_control_scan.csv') as f:rscan=list(csv.DictReader(f))
    r0,r4=rscan[0],rscan[-1]
    summary['control_comparison_Omega0_to4']={
        'fractional_slope_ratio':abs(float(r4['R'])/float(r0['R'])),
        'absolute_work_slope_ratio':abs(float(r4['W1'])/float(r0['W1'])),
        'flat_work_ratio':float(r4['W0'])/float(r0['W0'])}
    (RESULTS/'numerical_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    main()
    from plot_results import main as render
    render()
