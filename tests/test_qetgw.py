"""Independent checks for the causal finite-duration source-work calculation."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from qetgw import (Pulse,Geometry,CrossIntegral,bump,bump_norm,quadrature,
                   causal_margin,kernels,local_coefficients,work_values,
                   spectral_cross_check,sinc_derivatives,local_spatial_regulator)


def test_bump_and_pulse_normalization():
    p=Pulse();t,w=p.nodes(400)
    assert_allclose(w@p.evaluate(t)[0],1,rtol=1e-12)
    for z in [-2,-1,1,2]:
        assert_allclose(bump(z),np.zeros(3),atol=0)
    assert_allclose(bump_norm(),1.206900322437881,rtol=1e-12)


def test_pulse_derivatives():
    p=Pulse(.7,1.4,.3);t=np.linspace(-.3,.85,31);e=1e-5
    q,qp,qpp=p.evaluate(t)
    assert_allclose(qp,(p.evaluate(t+e)[0]-p.evaluate(t-e)[0])/(2*e),rtol=1e-6,atol=1e-7)
    assert_allclose(qpp,(p.evaluate(t+e)[1]-p.evaluate(t-e)[1])/(2*e),rtol=2e-6,atol=2e-6)


def test_ancilla_measurement_realizes_kraus_operators():
    sy=np.array([[0,-1j],[1j,0]]);X=np.diag([-.8,.1,1.2]);la=.43
    U=expm(-1j*la*np.kron(sy,X)).reshape(2,3,2,3)
    M0=(U[0,:,0,:]+U[1,:,0,:])/np.sqrt(2)
    M1=(U[0,:,0,:]-U[1,:,0,:])/np.sqrt(2)
    expected0=np.diag(np.cos(np.pi/4-la*np.diag(X)))
    expected1=np.diag(np.sin(np.pi/4-la*np.diag(X)))
    assert_allclose(M0,expected0,atol=1e-14)
    assert_allclose(M1,expected1,atol=1e-14)
    assert_allclose(M0.conj().T@M0+M1.conj().T@M1,np.eye(3),atol=1e-14)


def test_gaussian_measurement_covariance_identity():
    # Independent Gaussian-Hermite quadrature of E[Y sin(2 lambda X)].
    from scipy.special import roots_hermitenorm
    z,w=roots_hermitenorm(80);w=w/np.sqrt(2*np.pi)
    V=.8;C=-.19;la=.7;X=np.sqrt(V)*z
    val=w@((C/V)*X*np.sin(2*la*X))
    assert_allclose(val,2*la*np.exp(-2*la*la*V)*C,atol=1e-13)


def test_causal_schedule_rejects_spacelike_feedback():
    assert causal_margin(Pulse(),Pulse(center=6),Geometry())==1
    with pytest.raises(ValueError):
        CrossIntegral(Pulse(),Pulse(center=4),Geometry())
    with pytest.raises(ValueError): Pulse(T=0)


def test_momentum_kernel_by_finite_differences():
    g=Geometry(3,.2);t=.13;tp=6.23;e=1e-4
    W0,W1,G0,terms=kernels(t,tp,g,2.1,.3)
    def mixed(j):
        return (kernels(t+e,tp+e,g,2.1,.3)[j]-kernels(t+e,tp-e,g,2.1,.3)[j]
                -kernels(t-e,tp+e,g,2.1,.3)[j]+kernels(t-e,tp-e,g,2.1,.3)[j])/(4*e*e)
    assert_allclose(G0,mixed(0),rtol=4e-6)
    assert_allclose(sum(terms),mixed(1),rtol=4e-6)


def test_sinc_derivatives_at_origin():
    S,Sp,Spp=sinc_derivatives(np.array([0.,1e-8,.01]))
    assert_allclose([S[0],Sp[0],Spp[0]],[1,0,-1/3],atol=1e-15)
    assert np.isfinite(Spp).all()


@pytest.mark.parametrize('omega',[0.,1.,4.,12.])
def test_position_kernel_and_integration_by_parts(omega):
    v=CrossIntegral(Pulse(Omega=1.25),Pulse(Omega=1.25,center=6),n=220).evaluate(omega,.23)
    assert_allclose(v['C0'],v['C0_ibp'],atol=2e-13)
    assert_allclose(v['C1'],v['C1_ibp'],atol=2e-13)
    assert_allclose(v['C1'],v['H_part']+v['S_part']+v['mean_part'],atol=1e-16)
    assert_allclose(v['C1'],v['sum_part']+v['difference_part'],atol=1e-16)


def test_phase_and_orientation():
    A=Pulse(Omega=1.25);B=Pulse(Omega=1.25,center=6)
    v=CrossIntegral(A,B,n=160).evaluate(3,.4)
    vp=CrossIntegral(A,B,n=160).evaluate(3,.4+np.pi)
    vn=CrossIntegral(A,B,Geometry(3,np.pi/4),n=160).evaluate(3,.4)
    vr=CrossIntegral(A,B,Geometry(3,np.pi/2),n=160).evaluate(3,.4)
    assert_allclose(vp['C1'],-v['C1'],atol=1e-16)
    assert_allclose(vr['C1'],-v['C1'],atol=1e-16)
    assert abs(vn['C1'])<1e-18


def test_static_kernel_is_distance_variation():
    A=Pulse();B=Pulse(center=6);D=3;e=1e-4;phi=.24
    cplus=CrossIntegral(A,B,Geometry(D+e),n=180).c0
    cminus=CrossIntegral(A,B,Geometry(D-e),n=180).c0
    v=CrossIntegral(A,B,Geometry(D),n=180).evaluate(0,phi)
    assert_allclose(v['C1'],D*np.cos(phi)/2*(cplus-cminus)/(2*e),rtol=1e-8)


@pytest.mark.parametrize('Om',[0.,1.25,4.])
def test_local_source_costs_against_spectral_integrals(Om):
    v=local_coefficients(Omega=Om)
    assert v['V']>0 and v['Xi']>0 and v['K']>0
    assert_allclose(v['Xi'],v['Xi_spectral'],rtol=3e-10)
    assert_allclose(v['K'],v['K_spectral'],rtol=3e-9)


@pytest.mark.parametrize('kind',['field','momentum'])
def test_source_power_against_driven_oscillator(kind):
    p=Pulse(T=.8,Omega=1.2);k=1.9;coupling=.3
    def rhs(t,y):
        q,qp,_=p.evaluate(t);x,pp,work=y
        if kind=='field':
            return [pp,-k*k*x+coupling*q,-coupling*qp*x]
        return [pp+coupling*q,-k*k*x,coupling*qp*pp]
    sol=solve_ivp(rhs,(-p.T,p.T),[0.,0.,0.],rtol=2e-11,atol=2e-13,max_step=.004)
    x,pp,W=sol.y[:,-1]
    Q=p.fourier([k],n=400,center_phase=False)[0]
    expected=.5*coupling**2*Q**2*(k*k if kind=='momentum' else 1)
    assert_allclose(W,expected,rtol=2e-8,atol=1e-11)
    assert_allclose(W,.5*(pp*pp+k*k*x*x),rtol=2e-8,atol=1e-11)


def test_burst_area_formula_and_ibp():
    v=CrossIntegral(Pulse(),Pulse(center=6),n=220).burst(area=1)
    assert_allclose(v['C1'],v['C1_ibp'],atol=2e-13)
    assert_allclose(v['C1'],0.000125177280477497,rtol=1e-11)
    z=CrossIntegral(n=180).burst(area=0)
    assert z['C1']==0
    a=CrossIntegral(n=180).burst(area=2)
    assert_allclose(a['C1'],2*v['C1'],rtol=1e-10)


def test_causal_distance_asymptote():
    D=200.;v=CrossIntegral(Pulse(),Pulse(center=2*D),Geometry(D),n=140).burst(area=1)
    assert_allclose(v['R']*D,450/312,rtol=1e-4)


def test_short_pulse_cross_kernel_limit():
    A=Pulse(T=.004,Omega=1.25);B=Pulse(T=.004,Omega=1.25,center=6)
    v=CrossIntegral(A,B,n=120).evaluate(2)
    _,_,G0,terms=kernels(0.,6.,Geometry(),2)
    assert_allclose(v['R'],2*sum(terms)/G0,rtol=2e-4)


def test_budget_work_and_feedback_minimum():
    A=Pulse();B=Pulse(center=6);v=CrossIntegral(A,B,n=160).evaluate(2)
    w=work_values(v['C0'],v['C1'],A,B,EA=.1)
    assert_allclose(w['EA'],.1,atol=1e-15)
    M=-w['beta0']*w['Xi'];E=w['beta0']*M+.5*w['beta0']**2*w['Xi']
    assert_allclose(-E,w['W0'],rtol=1e-14)
    assert_allclose(w['W1']/w['W0'],v['R'],rtol=1e-14)
    assert 0<w['W0']<.1


def test_dimensional_scaling():
    A=Pulse(Omega=1.25);B=Pulse(Omega=1.25,center=6);g=Geometry(3)
    v=CrossIntegral(A,B,g,n=160).evaluate(2)
    v2=CrossIntegral(Pulse(2,.625,0),Pulse(2,.625,12),Geometry(6),n=160).evaluate(1)
    assert_allclose(v2['C0'],v['C0']/16,rtol=1e-13)
    assert_allclose(v2['C1'],v['C1']/16,rtol=1e-13)
    l1=local_coefficients(Omega=1.25);l2=local_coefficients(T=2,Omega=.625)
    for k,pow in [('V',4),('Xi',3),('K',5)]:assert_allclose(l2[k],l1[k]/2**pow,rtol=1e-13)


@pytest.mark.parametrize('omega',[1.,4.])
def test_independent_mode_sum(omega):
    A=Pulse(Omega=1.25);B=Pulse(Omega=1.25,center=6);g=Geometry()
    a=CrossIntegral(A,B,g,n=220).evaluate(omega,.3)
    b=spectral_cross_check(A,B,g,omega,.3)
    assert_allclose(a['C0'],b['C0'],atol=3e-11)
    assert_allclose(a['C1'],b['C1'],atol=3e-11)


def test_arbitrary_waveform_primitive_matches_monochromatic():
    ci=CrossIntegral(Pulse(Omega=1.25),Pulse(Omega=1.25,center=6),n=220)
    om=2.3;ph=.34
    a=ci.waveform(lambda u: np.sin(om*u+ph)/om)
    b=ci.evaluate(om,ph)
    assert_allclose(a['C1'],b['C1'],atol=2e-13)
