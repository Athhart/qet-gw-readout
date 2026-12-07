"""Independent numerical cross-checks and provenance records, with actual errors."""
from pathlib import Path
import json,sys,platform,csv
import numpy as np
import scipy,matplotlib
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator
from qetgw import *
ROOT=Path(__file__).resolve().parents[1]

def main():
    out={};A=Pulse(Omega=1.25);B=Pulse(Omega=1.25,center=6);g=Geometry()
    fine=CrossIntegral(A,B,g,n=320)
    convergence=[]
    for om in [0.,.5,1.,2.,4.,10.,30.,70.]:
        ref=fine.evaluate(om,.3)
        for n in [100,140,180,220,260]:
            v=CrossIntegral(A,B,g,n=n).evaluate(om,.3)
            convergence.append({'omega':om,'n':n,'C0_error':v['C0']-ref['C0'],
                'C1_error':v['C1']-ref['C1'],'IBP_error':v['C1_ibp']-v['C1'],
                'channel_error':v['sum_part']+v['difference_part']-v['C1']})
    out['quadrature']=convergence
    modes=[]
    for om in [1.,4.]:
        pos=fine.evaluate(om,.3);mode=spectral_cross_check(A,B,g,om,.3)
        modes.append({'omega':om,'C0_position':pos['C0'],'C0_mode':mode['C0'],
            'C1_position':pos['C1'],'C1_mode':mode['C1'],
            'absolute_error_C0':abs(pos['C0']-mode['C0']),'absolute_error_C1':abs(pos['C1']-mode['C1'])})
    out['independent_mode_sum']=modes
    lc=[]
    for Om in [0.,1.25,4.]:
        ref=local_coefficients(Omega=Om,kmax_scaled=600,n=900)
        for cutoff in [100,200,400]:
            v=local_coefficients(Omega=Om,kmax_scaled=cutoff)
            lc.append({'Omega':Om,'kmax_T':cutoff,'V_relative_error':v['V']/ref['V']-1,
                       'Xi_parseval_relative':v['Xi_spectral']/v['Xi']-1,
                       'K_parseval_relative':v['K_spectral']/v['K']-1})
    out['local_spectral_cutoffs']=lc
    # General profile integral evaluated independently, with its compact support known.
    def area_profile(fn,lo,hi):return quad(lambda u:float(fn(u)),lo,hi,epsabs=2e-13,epsrel=2e-13,limit=200)[0]
    profiles=[('wide_positive',lambda u:bump(u-3)[0],2,4),
              ('narrow_same_area',lambda u:2*bump(2*(u-3))[0],2.5,3.5),
              ('zero_area',lambda u:bump(2*(u-2.5))[0]-bump(2*(u-3.5))[0],2,4)]
    profile_results=[];integ=CrossIntegral(Pulse(),Pulse(center=6),g,n=260)
    for name,fn,lo,hi in profiles:
        area=area_profile(fn,lo,hi)
        # All endpoints are outside the burst. This primitive is exact on them;
        # it has values obtained by independent profile quadrature, not by reusing N.
        def prim(u):
            u=np.asarray(u);z=np.zeros_like(u);z[u>=hi]=area
            if np.any((u>lo)&(u<hi)):raise ValueError('Validation primitive only valid outside burst.')
            return z
        generic=integ.waveform(prim);closed=integ.burst(area)
        work=work_values(generic['C0'],generic['C1'],Pulse(),Pulse(center=6),EA=.1)
        profile_results.append({'profile':name,'area':area,**generic,'C1_closed':closed['C1'],
                                'W0':work['W0'],'W1':work['W1'],'eta0':work['eta0']})
    out['intervening_waveforms']=profile_results
    with open(ROOT/'data/burst_profile_comparison.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(profile_results[0]));w.writeheader();w.writerows(profile_results)
    # Causal asymptotes: hold tau/D=2 and burst area fixed, not tau itself.
    dst=[]
    for D in [12.,24.,48.,96.,192.]:
        v=CrossIntegral(Pulse(),Pulse(center=2*D),Geometry(D),n=160).burst(1.)
        dst.append({'D':D,'C0_D4':v['C0']*D**4,'C1_D5':v['C1']*D**5,'R_D':v['R']*D,
                    'R_D_asymptote':450/312})
    out['causal_distance_asymptotes']=dst
    # Translated zero-area pulse (Fig. 3): node/primitive refinement and direct kernel integration.
    A0,B0=Pulse(),Pulse(center=6)
    base=CrossIntegral(A0,B0,g,n=240);fine3=CrossIntegral(A0,B0,g,n=360);coarse3=CrossIntegral(A0,B0,g,n=180)
    xg,wg=quadrature(80);timing=[]
    for uc in [0.5,3.,5.5]:
        ref=base.waveform(bipolar_primitive(uc))
        refined=fine3.waveform(bipolar_primitive(uc,grid=16001))['R']-coarse3.waveform(bipolar_primitive(uc))['R']
        cuts=sorted({uc-1,uc,uc+1,*[c for c in (-1.,1.,5.,7.) if uc-1<c<uc+1]})
        direct=0.
        for lo,hi in zip(cuts[:-1],cuts[1:]):
            xi=(lo+hi)/2+(hi-lo)/2*xg
            direct+=float(((hi-lo)/2*wg)@(response_kernel(A0,B0,g,xi)*bipolar_profile(xi,uc)))
        timing.append({'center':uc,'R':ref['R'],'C1_primitive':ref['C1'],'C1_direct_kernel':direct,
                       'R_refinement_change':abs(refined),
                       'C1_direct_absolute_error':abs(direct-ref['C1'])})
    out['zero_area_timing']=timing
    out['max_zero_area_R_refinement_change']=max(r['R_refinement_change'] for r in timing)
    out['max_zero_area_C1_direct_error']=max(r['C1_direct_absolute_error'] for r in timing)
    d=1e-4;cplus=CrossIntegral(A,B,Geometry(3+d),n=240).c0;cminus=CrossIntegral(A,B,Geometry(3-d),n=240).c0
    pred=3/2*(cplus-cminus)/(2*d);actual=fine.evaluate(0)['C1']
    out['static_distance_derivative']={'prediction':pred,'kernel':actual,'relative_error':actual/pred-1}
    out['max_IBP_error_n180_plus']=max(abs(r['IBP_error']) for r in convergence if r['n']>=180)
    out['max_C1_error_n180_plus']=max(abs(r['C1_error']) for r in convergence if r['n']>=180)
    out['max_mode_C1_error']=max(r['absolute_error_C1'] for r in modes)
    out['all_claims_first_order_in_strain']=True
    out['limitations']=['normal neighborhood before conjugate points','massless free scalar plane-wave background',
                       'ideal classical work sources','finite smooth time point-spatial limit','no lab sensitivity calculation']
    (ROOT/'results/validation.json').write_text(json.dumps(out,indent=2))
    env={'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'scipy':scipy.__version__,
         'matplotlib':matplotlib.__version__}
    (ROOT/'results/environment.json').write_text(json.dumps(env,indent=2))
    print(json.dumps({k:out[k] for k in ['max_IBP_error_n180_plus','max_C1_error_n180_plus','max_mode_C1_error']},indent=2))
if __name__=='__main__':main()
