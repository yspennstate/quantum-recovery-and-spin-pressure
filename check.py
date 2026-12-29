"""Finite stress tests for Recovery.tex. Uses only generated inputs.
Run with python check.py. Exit status 0 means every tested inequality held.
The tests are examples. They cannot establish a probability or a limiting law.
"""
import itertools
import json
import math
import os
from collections import Counter
from pathlib import Path

for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[env] = "1"
import numpy as np

SEED = 872910
rng = np.random.default_rng(SEED)
counts = Counter()
stats = {}
tol = 2e-7

def require(ok, key):
    if not ok:
        raise AssertionError(key)
    counts[key] += 1

def small(x, key, threshold=tol):
    require(np.isfinite(x) and x <= threshold, key)
    stats[key] = max(float(x), stats.get(key, 0.0))

def root(x):
    v, w = np.linalg.eigh((x+x.conj().T)/2)
    if v.min() < -1e-9:
        raise ArithmeticError(v.min())
    return (w*np.sqrt(np.maximum(v,0))) @ w.conj().T

def haar(n):
    z = rng.normal(size=(n,n)) + 1j*rng.normal(size=(n,n))
    q,r = np.linalg.qr(z)
    return q * (np.diag(r)/abs(np.diag(r)))

def op(x):
    return np.linalg.norm(x,2)

def partial(x,c,d,which):
    t = x.reshape(c,d,c,d)
    return np.einsum("aiaj->ij",t) if which=="C" else np.einsum("aibi->ab",t)

def witness(p,L):
    """Active set solution to the l2-ball and coordinate-cap problem."""
    v=np.sqrt(p)
    z=np.zeros_like(v)
    left=np.where(v>0)[0]
    budget=1.
    cap=L**(-.5)
    while len(left):
        y=v[left]*(max(0.,budget)**.5/np.linalg.norm(v[left]))
        sat=y>cap
        if not np.any(sat):
            z[left]=y
            break
        z[left[sat]]=cap
        budget-=sat.sum()*cap**2
        left=left[~sat]
    require(z.max()<=cap+1e-12 and z@z<=1+1e-12,"witness feasible")
    return z

def independent_root(p,L):
    """Alternative one-dimensional dual search for the support function."""
    cap=L**(-.5)
    x=np.sqrt(p)
    lo,hi=0.,2.
    for _ in range(80):
        mid=(lo+hi)/2
        z=np.minimum(cap,x/mid)
        if z@z>1:
            lo=mid
        else:
            hi=mid
    return float(x@np.minimum(cap,x/hi))

def moment(p,t):
    w=p**(1/(1+t))
    pi=w/w.sum()
    s=-np.log(pi)
    return (1+t)*math.log(w.sum()),float(pi@s),s,pi

def conjugate(p,a):
    lo,hi=0.,1.
    for _ in range(57):
        t=(lo+hi)/2
        if moment(p,t)[1]<a:lo=t
        else:hi=t
    t=(lo+hi)/2
    return t,t*a-moment(p,t)[0]

def ranks(p,t):
    k,h,s,rho=moment(p,t)
    R=-math.log(min(p))
    B=2+2*math.log((1+R)*(2+R))
    vals=[]
    for side in [-1,1]:
        mask=(s-h)*side>=-1
        available=np.unique(np.floor(s[mask]))
        pool=[np.where(mask & (np.floor(s)==z))[0] for z in available]
        group=max(pool,key=lambda g:rho[g].sum())
        require(rho[group].sum()+1e-12>=1/((1+R)*(2+R)),"bin mass")
        y=(min if side<0 else max)(h,s[group[0]])
        vals.append(y)
        z=np.minimum(np.sqrt(rho),math.exp(-y/2))
        loss=t*(s-y)+np.maximum(0.,y-s)
        small(max(abs(np.sqrt(p)*z-rho*np.exp((k-t*y-loss)/2))),"tilt identity")
        require(max(loss[group])<=2+1e-12,"tilted loss")
        require(-2*math.log(np.sqrt(p)@z)<=t*y-k+B+1e-12,"two ranks")
    return (*vals,h)

def test_tensor():
    for n,m in [(1,1),(2,3),(5,4),(7,13),(8,8)]:
        for scale in [0.,1.,6.,20.]:
            x,y=np.exp(-scale*rng.uniform(size=n)),np.exp(-scale*rng.uniform(size=m))
            x/=x.sum();y/=y.sum()
            p=np.kron(x,y)
            for a in np.linspace(-2.,math.log(len(p))+2.,21):
                L=math.exp(a)
                phi=np.sqrt(p)@witness(p,L)
                small(abs(phi-independent_root(p,L)),"active set vs dual")
                t,E=conjugate(p,a)
                require(-2*math.log(phi)>=E-1e-10,"Holder")
                l,r,h=ranks(x,t)
                u,v,g=ranks(y,t)
                z=h+g
                X=max(l,z-v); Y=z-X
                require(l-1e-10<=X<=r+1e-10 and u-1e-10<=Y<=v+1e-10 and min(abs(X-l),abs(Y-v))<1e-9,"one endpoint")
                f=lambda w,b:-2*math.log(np.sqrt(w)@witness(w,math.exp(b)))
                require(f(p,z)<=f(x,X)+f(y,Y)+1e-9,"tensor budget")
                require(f(p,a)-E<=f(p,z)-(t*z-moment(p,t)[0])+1e-9,"endpoint reduction")

def test_channel(d,b,c):
    assert (d*b)%c==0
    r=d*b//c
    n=d*c
    L=n/r
    for _ in range(3):
        U=haar(d*b)
        S=math.sqrt(d*b/n)*U.reshape(c,r,d,b).transpose(3,1,0,2).reshape(b*r,n)
        def H(A):
            return math.sqrt(L)*np.kron(A.T,np.eye(r))@S
        def K(H):
            return partial(root(H.conj().T@H),c,d,"C")/c
        for bits in itertools.product([0.,1.],repeat=b):
            if not any(bits):continue
            A=np.repeat(bits,r)[:,None]*S
            T=partial(A.conj().T@A,c,d,"A")/d
            require(op(A)<=30*math.sqrt(1+sum(bits)/L),"all subsets first")
            require(op(T)<=900*(1/d**2+sum(bits)/L),"all subsets second")
        for h in range(1,b+1):
            for p in [np.r_[np.ones(h)/h,np.zeros(b-h)],rng.dirichlet(np.full(b,.3))]:
                rng.shuffle(p)
                z=witness(p,L)
                F=float(z@np.sqrt(p))
                if np.allclose(p[p>0],1/h,rtol=0,atol=1e-14):
                    small(abs(F*F-min(1,h/L)),"flat spectrum")
                A=H(np.diag(np.sqrt(p)))
                W=H(np.diag(z))
                small(op(partial(A.conj().T@A,c,d,"C")/c-np.eye(d)),"channel trace")
                small(op(partial(W.conj().T@A,c,d,"C")/c-np.eye(d)*F),"identity component")
                G=root(A.conj().T@A)
                C=K(A)
                require(np.linalg.eigvalsh(C)[0]>=F/op(W)-tol,"Petz witness actual norm")
                require(np.linalg.eigvalsh(G-W.conj().T@A/op(W))[0]>=-tol,"operator comparison")
                kraus=G.reshape(c,d,c,d).transpose(0,2,1,3).reshape(c*c,d,d)/math.sqrt(c)
                M=sum(np.kron(E.conj(),E) for E in kraus)
                v=np.eye(d).ravel()
                small(op(M-M.conj().T),"Petz self-adjoint")
                require(np.linalg.eigvalsh(M-np.outer(v,v)/d)[0]>=-tol,"blind projection order")
                Q=haar(b)
                X=(Q*np.sqrt(p))@Q.conj().T
                Y=np.diag(np.sqrt(p))
                eps=np.linalg.norm(X-Y)
                small(abs(np.linalg.norm(H(X)-A)-math.sqrt(n)*eps),"canonical HS")
                require(op(K(H(X))-C)<=math.sqrt(2*d)*eps+tol,"adaptive continuity")
                V=haar(c)
                w=rng.random(c)
                q=(V*(w*math.sqrt(c)/np.linalg.norm(w)))@V.conj().T
                T=A@np.kron(q,np.eye(d))
                val=np.linalg.svd(T,compute_uv=False).sum()/n
                require(val<=min(1.,60/d+30*(1+math.sqrt(2))*F+2*F)+tol,"converse samples")
                counts['spectra']+=1

def test_cuts():
    for n in range(2,9):
        for _ in range(6):
            # Two blocks with noncommuting terms across a single interface.
            size=n*n
            U=haar(size)
            X=U@np.diag(rng.uniform(-.3,.3,size=size))@U.conj().T
            a,b=rng.uniform(-3,3,size=n),rng.uniform(-3,3,size=n)
            A=np.diag(np.add.outer(a,b).ravel())
            def weights(H):
                w=np.exp(-np.linalg.eigvalsh(H))
                return w/w.sum()
            p,q=weights(A),weights(A+X)
            require(np.max(abs(np.log(p)-np.log(q)))<=2*op(X)+tol,"Weyl normalized")
            for L in [.25,1.,1.5,n,3*n**2]:
                ratio=(np.sqrt(p)@witness(p,L))/(np.sqrt(q)@witness(q,L))
                require(abs(math.log(ratio))<=op(X)+tol,"rank perturbation")
                for t in [0.,.25,.5,1.]:
                    require(abs(moment(p,t)[0]-moment(q,t)[0])<=2*op(X)+tol,"pressure perturbation")

if __name__=="__main__":
    cases=[(1,1,1),(1,4,2),(2,2,1),(2,2,4),(3,4,3),(2,6,4),(4,4,8),(3,6,9),(4,6,3),(3,5,5),(3,6,18)]
    test_tensor()
    test_cuts()
    for case in cases:test_channel(*case)
    print(json.dumps(dict(seed=SEED,dimensions_d_b_c=cases,counts=dict(counts),
                          worst_residuals={k:float("%.3g"%v) for k,v in stats.items()},
                          numpy=np.__version__,scope="Finite numerical controls only"),indent=2,sort_keys=True))
