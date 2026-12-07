"""Weak-plane-GW energetic readout with smooth, time-ordered QET controls.

Natural units c=hbar=1. All computed GW corrections are *coefficients* of h0.
The default physical schedule obeys t_B-T_B > t_A+T_A+D (after wavefront).
Spatial point-probe values are defined as the limit of compact spatial
smearings at fixed smooth time profiles; the local variance/costs are finite.
No field-amplitude covariance is substituted for a momentum covariance.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.special import roots_legendre
from scipy.integrate import simpson, cumulative_simpson
from scipy.interpolate import CubicSpline

@lru_cache(maxsize=32)
def quadrature(n: int):
    if n < 8:
        raise ValueError('Use at least 8 Gauss-Legendre nodes.')
    x,w=roots_legendre(n)
    x.setflags(write=False); w.setflags(write=False)
    return x,w

def bump(v):
    """C-infinity compact bump and its first two derivatives."""
    v=np.asarray(v,dtype=float)
    b=np.zeros_like(v); bp=np.zeros_like(v); bpp=np.zeros_like(v)
    m=np.abs(v)<1
    z=v[m]; a=1-z*z
    b[m]=np.exp(1-1/a)
    lp=-2*z/a**2
    lpp=-2/a**2-8*z*z/a**3
    bp[m]=b[m]*lp
    bpp[m]=b[m]*(lp*lp+lpp)
    return b,bp,bpp

@lru_cache(maxsize=1)
def bump_norm():
    x,w=quadrature(500)
    return float(w @ bump(x)[0])

@dataclass(frozen=True)
class Pulse:
    T: float = 1.0
    Omega: float = 0.0
    center: float = 0.0
    def __post_init__(self):
        if not np.isfinite([self.T,self.Omega,self.center]).all() or self.T<=0:
            raise ValueError('T must be positive and all pulse parameters finite.')
    def evaluate(self,t):
        t=np.asarray(t,dtype=float)
        v=(t-self.center)/self.T
        b,bp,bpp=bump(v); u=t-self.center
        co=np.cos(self.Omega*u); si=np.sin(self.Omega*u)
        N=bump_norm(); T=self.T; Om=self.Omega
        q=b*co/(T*N)
        qp=(bp*co/T-Om*b*si)/(T*N)
        qpp=(bpp*co/T**2-2*Om*bp*si/T-Om**2*b*co)/(T*N)
        return q,qp,qpp
    def nodes(self,n=180):
        x,w=quadrature(n)
        return self.center+self.T*x,self.T*w
    def fourier(self,k,n=300,center_phase=True):
        """Integral q(t) exp(-i k t) dt. Even local envelope evaluated stably."""
        k=np.atleast_1d(k).astype(float)
        x,w=quadrature(n)
        weight=w*bump(x)[0]*np.cos(self.Omega*self.T*x)/bump_norm()
        out=np.cos(np.outer(k*self.T,x)) @ weight
        return out*np.exp(-1j*k*self.center) if center_phase else out

@dataclass(frozen=True)
class Geometry:
    D: float = 3.0
    psi: float = 0.0
    z0: float = 0.0
    def __post_init__(self):
        if not np.isfinite([self.D,self.psi,self.z0]).all() or self.D<=0:
            raise ValueError('D must be positive and geometry parameters finite.')
    @property
    def antenna(self):
        return float(np.cos(2*self.psi))

def causal_margin(A:Pulse,B:Pulse,g:Geometry,ell=0.):
    if not np.isfinite(ell) or ell < 0:
        raise ValueError('The spatial regulator radius must be finite and nonnegative.')
    return B.center-B.T-(A.center+A.T)-g.D-2*ell

def sinc_derivatives(x):
    """sinc and derivatives with respect to its dimensionless argument."""
    x=np.asarray(x,dtype=float)
    S=np.sinc(x/np.pi); Sp=np.empty_like(x); Spp=np.empty_like(x)
    m=np.abs(x)<0.03; z=x[m]; z2=z*z
    Sp[m]=-z/3+z*z2/30-z*z2*z2/840+z*z2**3/45360
    Spp[m]=-1/3+z2/10-z2*z2/168+z2**3/6480-z2**4/443520
    z=x[~m]
    Sp[~m]=(z*np.cos(z)-np.sin(z))/z**2
    Spp[~m]=-np.sin(z)/z-2*np.cos(z)/z**2+2*np.sin(z)/z**3
    return S,Sp,Spp

def kernels(t,tp,g:Geometry,omega,phase=0.):
    """Real off-null W0,W1,G0 and the three additive terms of G1.

    Valid on either side of the light cone, with a strictly positive margin.
    phase is the GW phase at u=0, not the strain amplitude.
    """
    t=np.asarray(t,dtype=float); tp=np.asarray(tp,dtype=float)
    if not np.isfinite(t).all() or not np.isfinite(tp).all() or not np.isfinite([omega,phase]).all():
        raise ValueError('Times, frequency and phase must be finite.')
    s=t-tp; m=(t+tp)/2; den=g.D**2-s*s
    # Relative, unit-independent guard: no fixed dimensional cutoff.
    if np.any(np.abs(den) <= 64*np.finfo(float).eps*(g.D**2+s*s)):
        raise ValueError('Null or numerically unresolved separation: use the distributional kernel.')
    H=den**-2; Hp=4*s*den**-3; Hpp=4*den**-3+24*s*s*den**-4
    S,Sp,Spp=sinc_derivatives(omega*s/2)
    Sp=Sp*(omega/2); Spp=Spp*(omega/2)**2
    theta=omega*(m-g.z0)+phase
    pref=g.D**2*g.antenna/(4*np.pi**2)*np.cos(theta)
    W0=1/(4*np.pi**2*den)
    W1=-pref*H*S
    G0=-(g.D**2+3*s*s)/(2*np.pi**2*den**3)
    terms=np.array([pref*S*Hpp,pref*(2*Sp*Hp+Spp*H),pref*(omega**2/4)*S*H])
    return W0,W1,G0,terms

class CrossIntegral:
    """Cached two-time grid. enforce_causal=False is only for labeled diagnostics."""
    def __init__(self,A=Pulse(),B=Pulse(center=6.),g=Geometry(),n=180,enforce_causal=True):
        if enforce_causal and causal_margin(A,B,g)<=0:
            raise ValueError('Feedback must begin after the last direct wavefront.')
        # Check the complete compact supports, not only quadrature nodes.
        s_lo=(A.center-A.T)-(B.center+B.T)
        s_hi=(A.center+A.T)-(B.center-B.T)
        if any(s_lo <= root <= s_hi for root in (-g.D,g.D)):
            raise ValueError('The complete control supports touch or cross the light cone.')
        self.A,self.B,self.g,self.n=A,B,g,n
        t,wa=A.nodes(n); tp,wb=B.nodes(n)
        self.t=t[:,None]; self.tp=tp[None,:]
        self.measure=wa[:,None]*wb[None,:]
        self.qA,self.dqA,_=A.evaluate(self.t)
        self.qB,self.dqB,_=B.evaluate(self.tp)
        self.weight=self.measure*self.qA*self.qB
        summands=self.weight*kernels(self.t,self.tp,g,0)[2]
        self.c0=float(np.sum(summands))
        self.c0_abs_sum=float(np.sum(np.abs(summands)))
    def response_ratio(self,C1):
        """Return 2 C1/C0 only for a numerically resolved nonzero denominator.

        The cancellation guard is relative to the absolute integrand sum. It
        preserves length-unit covariance and does not replace convergence tests.
        Absolute C0, C1 and work slopes remain available when R is NaN.
        """
        if abs(self.c0) <= 128*np.finfo(float).eps*self.c0_abs_sum:
            return np.nan
        return 2*C1/self.c0
    def evaluate(self,omega,phase=0.):
        W0,W1,G0,terms=kernels(self.t,self.tp,self.g,omega,phase)
        contributions=np.array([np.sum(self.weight*term) for term in terms])
        c1=float(np.sum(contributions))
        c1_ibp=float(np.sum(self.measure*self.dqA*self.dqB*W1))
        c0_ibp=float(np.sum(self.measure*self.dqA*self.dqB*W0))
        # Exact sum/difference identity for the local phase origins t_A,t_B.
        a=self.A.Omega*(self.t-self.A.center)
        b=self.B.Omega*(self.tp-self.B.center)
        envA=bump((self.t-self.A.center)/self.A.T)[0]/(self.A.T*bump_norm())
        envB=bump((self.tp-self.B.center)/self.B.T)[0]/(self.B.T*bump_norm())
        sumweight=self.measure*envA*envB*np.cos(a+b)/2
        diffweight=self.measure*envA*envB*np.cos(a-b)/2
        G1=np.sum(terms,axis=0)
        plus=float(np.sum(sumweight*G1)); minus=float(np.sum(diffweight*G1))
        ratio=self.response_ratio(c1)
        return dict(C0=self.c0,C1=c1,R=ratio,C1_ibp=c1_ibp,C0_ibp=c0_ibp,
                    H_part=float(contributions[0]),S_part=float(contributions[1]),
                    mean_part=float(contributions[2]),sum_part=plus,difference_part=minus)
    def waveform(self, primitive):
        """First-order response for a user-supplied primitive of g_+(u).

        primitive(u) must return an antiderivative of the dimensionless
        strain profile (h_+=h0*g_+). Uses integration by parts, not analytic
        derivatives of the waveform. Supports must remain strictly off null.
        """
        u=self.t-self.g.z0; up=self.tp-self.g.z0; s=u-up
        if np.any(s == 0):
            raise ValueError('This waveform helper requires nonzero time separations.')
        mean=(np.asarray(primitive(u))-np.asarray(primitive(up)))/s
        if not np.isfinite(mean).all(): raise ValueError('Nonfinite waveform primitive.')
        W1=-(self.g.D**2*self.g.antenna/(4*np.pi**2))*mean/(self.g.D**2-s*s)**2
        C1=float(np.sum(self.measure*self.dqA*self.dqB*W1))
        return dict(C0=self.c0,C1=C1,R=self.response_ratio(C1))

    def burst(self,area=1.):
        """A compact GW lies wholly between the two control intervals.

        area = integral h(u)/h0 du. Endpoints are in flat regions. The result
        depends on the area, not on the waveform shape within that interval.
        """
        if self.A.center+self.A.T >= self.B.center-self.B.T:
            raise ValueError('An intervening burst requires Alice to finish before Bob begins.')
        if not np.isfinite(area):
            raise ValueError('The signed strain-profile integral must be finite.')
        s=self.t-self.tp; den=self.g.D**2-s*s
        H=den**-2; Hp=4*s*den**-3; Hpp=4*den**-3+24*s*s*den**-4
        BD=self.g.D**2*self.g.antenna/(4*np.pi**2)
        # hbar = -area/s, for t<t' straddling the entire wave.
        W1=BD*area*H/s
        G1=-BD*area*(Hpp/s-2*Hp/s**2+2*H/s**3)
        C1=float(np.sum(self.weight*G1))
        return dict(C0=self.c0,C1=C1,R=self.response_ratio(C1),
                    C1_ibp=float(np.sum(self.measure*self.dqA*self.dqB*W1)))

def response_kernel(A:Pulse,B:Pulse,g:Geometry,xi,n=140,polarization='+'):
    """Temporal response kernel K_P(xi) of Eq. (B3), so that C1 = sum_P int K_P g_P du.

    Alice's time integral is truncated above and Bob's below at xi+z0; each
    nonempty interval uses its own n-node Gauss-Legendre rule.
    """
    F=g.antenna if polarization=='+' else float(np.sin(2*g.psi))
    x,w=quadrature(n); out=[]
    for c in np.atleast_1d(np.asarray(xi,dtype=float))+g.z0:
        a0,a1=A.center-A.T,min(A.center+A.T,c)
        b0,b1=max(B.center-B.T,c),B.center+B.T
        if a1<=a0 or b1<=b0:
            out.append(0.); continue
        t=(a0+a1)/2+(a1-a0)/2*x; wt=(a1-a0)/2*w
        tp=(b0+b1)/2+(b1-b0)/2*x; wtp=(b1-b0)/2*w
        dqA=A.evaluate(t)[1]; dqB=B.evaluate(tp)[1]
        s=t[:,None]-tp[None,:]
        integrand=(wt*dqA)[:,None]*(wtp*dqB)[None,:]/((tp[None,:]-t[:,None])*(g.D**2-s*s)**2)
        out.append(-g.D**2*F/(4*np.pi**2)*float(np.sum(integrand)))
    return np.array(out)

def bipolar_profile(u,center,T=1.):
    """Zero-area waveform of Eq. (44), support [center-T, center+T]."""
    u=np.asarray(u,dtype=float)
    return bump(2*(u-center)/T+1)[0]-bump(2*(u-center)/T-1)[0]

def bipolar_primitive(center,T=1.,grid=8001):
    """Interpolated primitive of the two lobes of Eq. (44), for CrossIntegral.waveform."""
    x=np.linspace(-1.,1.,grid)
    cdf=cumulative_simpson(bump(x)[0],x=x,initial=0.); spline=CubicSpline(x,cdf); half=T/2
    def lobe(u,c):
        v=(u-c)/half
        return half*np.where(v<=-1.,0.,np.where(v>=1.,cdf[-1],spline(np.clip(v,-1.,1.))))
    def primitive(u):
        u=np.asarray(u,dtype=float)
        return lobe(u,center-half)-lobe(u,center+half)
    return primitive

@lru_cache(maxsize=128)
def local_coefficients(T=1.,Omega=0.,n=640,kmax_scaled=400.):
    """Point-probe limit with *finite smooth time sampling*.

    Xi = (2pi)^-1 integral q'^2 dt; K = (2pi)^-1 integral q''^2 dt.
    V = (4pi^2)^-1 integral_0^infty k^3 |qtilde(k)|^2 dk.
    Spectral K and Xi are returned as independent checks, not used as costs.
    """
    P=Pulse(T=T,Omega=Omega); t,w=P.nodes(n)
    q,qp,qpp=P.evaluate(t)
    Xi=float(w @ (qp*qp)/(2*np.pi))
    K=float(w @ (qpp*qpp)/(2*np.pi))
    # Composite Gauss rule avoids subtractive/endpoint errors in oscillatory tails.
    edges=np.linspace(0,kmax_scaled/T,int(np.ceil(kmax_scaled/2))+1)
    xx,ww=quadrature(24)
    k=((edges[:-1]+edges[1:])[:,None]/2+(edges[1:]-edges[:-1])[:,None]*xx/2).ravel()
    wk=((edges[1:]-edges[:-1])[:,None]*ww/2).ravel()
    Q=P.fourier(k,n=max(n,400),center_phase=False)
    V=float(wk@(k**3*Q**2)/(4*np.pi**2))
    Xis=float(wk@(k*k*Q**2)/(2*np.pi**2))
    Ks=float(wk@(k**4*Q**2)/(2*np.pi**2))
    return dict(V=V,Xi=Xi,K=K,Xi_spectral=Xis,K_spectral=Ks,
                integral_q=float(w@q),kmax=kmax_scaled/T,nk=len(k))

def work_values(C0,C1,A:Pulse,B:Pulse,EA=0.1,lam=None,c0_abs_sum=None):
    """Work and its h0 slope. The cost of each temporal control is included.

    EA is the specified Alice source work when lam is None. Outside the
    symmetric point-probe model, nonzero local h0 corrections must be added.
    Pass the CrossIntegral.c0_abs_sum scale to keep its cancellation guard
    on the returned fractional response; absolute energies are still returned.
    """
    if not np.isfinite([C0,C1,EA]).all() or EA <= 0:
        raise ValueError('Covariances must be finite and Alice input energy positive.')
    if lam is not None and (not np.isfinite(lam) or lam <= 0):
        raise ValueError('An explicit Alice strength must be finite and positive.')
    if c0_abs_sum is not None and (not np.isfinite(c0_abs_sum) or c0_abs_sum < 0):
        raise ValueError('The absolute quadrature scale must be finite and nonnegative.')
    ca=local_coefficients(A.T,A.Omega); cb=local_coefficients(B.T,B.Omega)
    l2=2*EA/ca['K'] if lam is None else lam**2
    EA_actual=l2*ca['K']/2
    fac=2*l2*np.exp(-4*l2*ca['V'])/cb['Xi']
    W0=fac*C0*C0; slope=2*fac*C0*C1
    M0=2*np.sqrt(l2)*np.exp(-2*l2*ca['V'])*C0
    unresolved = C0 == 0 or (c0_abs_sum is not None and
                            abs(C0) <= 128*np.finfo(float).eps*c0_abs_sum)
    ratio = np.nan if unresolved else 2*C1/C0
    return dict(W0=W0,W1=slope,eta0=W0/EA_actual,eta1=slope/EA_actual,
                EA=EA_actual,lambda_A=np.sqrt(l2),Xi=cb['Xi'],K=ca['K'],V=ca['V'],
                beta0=-M0/cb['Xi'],prefactor=fac,R=ratio)

def spatial_form_factor(z,n=200):
    """Fourier transform of a normalized radial compact profile b(r/ell)."""
    z=np.atleast_1d(z).astype(float)
    x,w=quadrature(n); r=(x+1)/2; wr=w/2
    density=wr*r*r*bump(r)[0]
    out=[]
    for i in range(0,len(z),2048):
        out.append(np.sinc(np.outer(z[i:i+2048],r)/np.pi)@density/density.sum())
    return np.concatenate(out)

def local_spatial_regulator(T=1.,Omega=0.,ell=0.,kmax_scaled=160.,nk=3201):
    """Independent spectral local coefficients with finite compact radius ell."""
    if not np.isfinite(ell) or ell < 0:
        raise ValueError('The spatial regulator radius must be finite and nonnegative.')
    p=Pulse(T,Omega); k=np.linspace(0,kmax_scaled/T,nk)
    Q=p.fourier(k,n=450,center_phase=False)
    F=spatial_form_factor(k*ell) if ell else np.ones_like(k)
    f2=F*F*Q*Q
    return dict(V=float(simpson(k**3*f2,x=k)/(4*np.pi**2)),
                Xi=float(simpson(k**2*f2,x=k)/(2*np.pi**2)),
                K=float(simpson(k**4*f2,x=k)/(2*np.pi**2)))

def spectral_cross0(A,B,g,kmax=160.,nk=6401,ell=0.):
    """Independent 3D mode sum reduced to one radial integral."""
    k=np.linspace(0,kmax,nk)
    QA=A.fourier(k,n=500); QB=B.fourier(k,n=500)
    F=spatial_form_factor(k*ell) if ell else np.ones_like(k)
    f=k**3*F**2*np.real(QA*QB.conj())*np.sinc(k*g.D/np.pi)
    return float(simpson(f,x=k)/(4*np.pi**2))

def spectral_cross1(A,B,g,omega,phase=0.,kmax=100.,nk=4001,nmu=260):
    """Independent linearized mode sum for the temporal point-probe limit.

    Uses the shifted positive-null-frequency mode coefficients, azimuthally
    integrated using J_2. Not the differentiated position-space kernel.
    This validator currently assumes z_A=z_B=z0 and identical local pulses.
    """
    from scipy.special import jv
    if omega==0: raise ValueError('Use the static derivative check at omega=0.')
    if A.T!=B.T or A.Omega!=B.Omega:
        raise ValueError('The independent mode-sum check assumes identical shapes.')
    k=np.linspace(0,kmax,nk); mu,wm=quadrature(nmu)
    I=jv(2,np.outer(k*g.D,np.sqrt(1-mu*mu)))@(wm*(1+mu))
    Q=A.fourier(k,n=500,center_phase=False)
    Qm=A.fourier(k-omega,n=500,center_phase=False)
    Qp=A.fourier(k+omega,n=500,center_phase=False)
    tau=B.center-A.center; ph=phase+omega*(A.center-g.z0)
    Rm=np.cos(k*tau+ph)+np.cos((k-omega)*tau-ph)
    Rp=np.cos(k*tau-ph)+np.cos((k+omega)*tau+ph)
    f=k**3*I*Q*((k-omega)*Qm*Rm-(k+omega)*Qp*Rp)
    return float(-g.antenna*simpson(f,x=k)/(32*np.pi**2*omega))

def spectral_cross_check(A,B,g,omega,phase=0.,kmax=240.,panel_width=2.,order=32,nmu=650):
    """Composite-Gauss independent flat and first-order mode-sum validation."""
    from scipy.special import jv
    edges=np.linspace(0,kmax,int(np.ceil(kmax/panel_width))+1)
    x,w=quadrature(order)
    k=((edges[:-1]+edges[1:])[:,None]/2+(edges[1:]-edges[:-1])[:,None]*x/2).ravel()
    wk=((edges[1:]-edges[:-1])[:,None]*w/2).ravel()
    Q=A.fourier(k,n=600,center_phase=False)
    Qb=B.fourier(k,n=600,center_phase=False)
    tau=B.center-A.center
    C0=float(wk@(k**3*Q*Qb*np.cos(k*tau)*np.sinc(k*g.D/np.pi))/(4*np.pi**2))
    if omega==0: return {'C0':C0,'C1':np.nan}
    if A.T!=B.T or A.Omega!=B.Omega: raise ValueError('identical pulse shapes required')
    mu,wm=quadrature(nmu)
    I=jv(2,np.outer(k*g.D,np.sqrt(1-mu*mu)))@(wm*(1+mu))
    Qm=A.fourier(k-omega,n=600,center_phase=False)
    Qp=A.fourier(k+omega,n=600,center_phase=False)
    ph=phase+omega*(A.center-g.z0)
    Rm=np.cos(k*tau+ph)+np.cos((k-omega)*tau-ph)
    Rp=np.cos(k*tau-ph)+np.cos((k+omega)*tau+ph)
    C1=float(-g.antenna*(wk@(k**3*I*Q*((k-omega)*Qm*Rm-(k+omega)*Qp*Rp)))/(32*np.pi**2*omega))
    return {'C0':C0,'C1':C1}
