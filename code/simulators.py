"""Deterministic dimensionless benchmark simulators; no external data are required."""
import numpy as np
from numba import njit, prange

@njit(parallel=True, cache=True)
def diffusion(x, cells=512):
    out=np.empty(len(x))
    for r in prange(len(x)):
        a=x[r]; weights=np.empty(cells); sx=0.; sw=0.
        for j in range(cells):
            z=(j+.5)/cells
            logk=.8*a[0]+.6*a[1]*np.cos(np.pi*z)+.5*a[2]*np.sin(2*np.pi*z)+.3*a[3]*np.cos(4*np.pi*z)+.25*a[4]*np.sin(8*np.pi*z)+.2*a[5]*np.cos(16*np.pi*z)
            weights[j]=np.exp(-logk); sw+=weights[j]; sx+=z*weights[j]
        c=sx/sw; u=0.; peak=0.
        for j in range(cells):
            u+=(c-(j+.5)/cells)*weights[j]/cells
            peak=max(peak,u)
        out[r]=peak*np.exp(.8*a[6]+.6*a[7])
    return out

@njit(cache=True)
def accel(t,q,v,zeta,kappa,force,omega,phase):
    return force*np.cos(omega*t+phase)-2*zeta*v-q-kappa*q*q*q

@njit(parallel=True, cache=True)
def oscillator(x,dt=.02,kappa_scale=1.):
    out=np.empty(len(x)); steps=int(round(40/dt))
    for r in prange(len(x)):
        a=x[r]; z=.125+.075*a[0]; k=(.9+.6*a[1])*kappa_scale
        f=.85+.45*a[2]; w=1.+.3*a[3]; phase=np.pi*(a[4]+1)
        q=.1*a[5]; v=0.; peak=abs(q)
        for j in range(steps):
            t=j*dt
            k1q=v; k1v=accel(t,q,v,z,k,f,w,phase)
            k2q=v+dt*k1v/2; k2v=accel(t+dt/2,q+dt*k1q/2,v+dt*k1v/2,z,k,f,w,phase)
            k3q=v+dt*k2v/2; k3v=accel(t+dt/2,q+dt*k2q/2,v+dt*k2v/2,z,k,f,w,phase)
            k4q=v+dt*k3v; k4v=accel(t+dt,q+dt*k3q,v+dt*k3v,z,k,f,w,phase)
            q+=dt*(k1q+2*k2q+2*k3q+k4q)/6; v+=dt*(k1v+2*k2v+2*k3v+k4v)/6
            peak=max(peak,abs(q))
        out[r]=peak
    return out

@njit(parallel=True, cache=True)
def epidemic(x,dt=.05,euler=False):
    out=np.empty(len(x)); steps=int(round(120/dt))
    for r in prange(len(x)):
        a=x[r]; beta=.5+.3*a[0]; gamma=.165+.085*a[1]
        i=.0105+.0095*a[2]; s=1-i; peak=i
        for j in range(steps):
            b1=beta*(1+.4*np.sin(2*np.pi*j*dt/(30+10*a[3])+np.pi*(a[4]+1)))
            b2=beta*(1+.4*np.sin(2*np.pi*(j+.5)*dt/(30+10*a[3])+np.pi*(a[4]+1)))
            b4=beta*(1+.4*np.sin(2*np.pi*(j+1)*dt/(30+10*a[3])+np.pi*(a[4]+1)))
            k1s=-b1*s*i; k1i=b1*s*i-gamma*i
            if euler:
                s+=dt*k1s; i+=dt*k1i
            else:
                s2=s+dt*k1s/2; i2=i+dt*k1i/2; k2s=-b2*s2*i2; k2i=-k2s-gamma*i2
                s3=s+dt*k2s/2; i3=i+dt*k2i/2; k3s=-b2*s3*i3; k3i=-k3s-gamma*i3
                s4=s+dt*k3s; i4=i+dt*k3i; k4s=-b4*s4*i4; k4i=-k4s-gamma*i4
                s+=dt*(k1s+2*k2s+2*k3s+k4s)/6; i+=dt*(k1i+2*k2i+2*k3i+k4i)/6
            peak=max(peak,i)
        out[r]=peak
    return out

MODEL_SPECS={
 'diffusion':{'dim':8,'function':diffusion,'high':{'cells':512},'accurate':{'cells':64},'coarse':{'cells':8},'refined':{'cells':1024}},
 'oscillator':{'dim':6,'function':oscillator,'high':{'dt':.02},'accurate':{'dt':.2},'coarse':{'dt':.2,'kappa_scale':.5},'refined':{'dt':.01}},
 'epidemic':{'dim':5,'function':epidemic,'high':{'dt':.05},'accurate':{'dt':1.},'coarse':{'dt':1.,'euler':True},'refined':{'dt':.025}}
}
