"""Figures for the Research pages. All data are simulated.
Run from the site folder:  python3 _scripts/make_figures.py"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
OUT="images/"  # run from the site folder: python3 _scripts/make_figures.py
OR="#c2410c"; NI="#1f3a5f"; GR="#5b6b7c"; LG="#d9dee5"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":12,"axes.edgecolor":GR,"axes.labelcolor":"#1b2a3a",
  "xtick.color":GR,"ytick.color":GR,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":110,"savefig.dpi":110})
rng=np.random.default_rng(7)

# ---------- simulators ----------
def poisson(lam): n=rng.poisson(lam); return rng.random((n,2))
def thomas(kappa,mu,sigma,torus=True):
    P=rng.random((rng.poisson(kappa),2)); pts=[]
    for p in P:
        k=rng.poisson(mu); pts.append(p+sigma*rng.standard_normal((k,2)))
    X=np.vstack(pts) if pts else np.zeros((0,2))
    return (X%1.0) if torus else X[(X>=0).all(1)&(X<=1).all(1)], P
def matern2(lam0,R):
    X=rng.random((rng.poisson(lam0),2)); m=rng.random(len(X))
    D=torus_d(X); np.fill_diagonal(D,np.inf)
    keep=[not np.any((D[i]<R)&(m<m[i])) for i in range(len(X))]
    return X[np.array(keep,bool)]
def torus_d(X):
    d=np.abs(X[:,None,:]-X[None,:,:]); d=np.minimum(d,1-d); return np.sqrt((d**2).sum(-1))

# ---------- Figure 1: patterns ----------
T=60; mu_h=0.35; n_br=0.75; beta=1.0
def hawkes(T):
    ev=list(rng.uniform(0,T,rng.poisson(mu_h*T))); gen=[0]*len(ev); i=0
    while i<len(ev):
        for _ in range(rng.poisson(n_br)):
            t=ev[i]+rng.exponential(1/beta)
            if t<T: ev.append(t); gen.append(gen[i]+1)
        i+=1
    o=np.argsort(ev); return np.array(ev)[o]
fig,ax=plt.subplots(1,3,figsize=(15,4.8),gridspec_kw={"width_ratios":[1,1,1.6]})
X=poisson(150)
ax[0].scatter(*X.T,s=14,c=NI); ax[0].set_title("Poisson: no interaction",color="#1b2a3a")
Y,P=thomas(12,12,0.025,torus=False)
ax[1].scatter(*Y.T,s=14,c=NI); ax[1].scatter(*P.T,s=60,marker="x",c=OR,lw=2,label="cluster centres (hidden)")
ax[1].set_title("Neyman–Scott: clustered",color="#1b2a3a"); ax[1].legend(loc="lower left",fontsize=9,frameon=False)
for a in ax[:2]:
    a.set_xlim(0,1); a.set_ylim(0,1); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(True)
ev=hawkes(T); tt=np.linspace(0,T,3000)
lam=mu_h+np.array([n_br*beta*np.exp(-beta*(t-ev[ev<t])).sum() for t in tt])
ax[2].plot(tt,lam,c=OR,lw=1.6,label="intensity λ(t)")
ax[2].vlines(ev,0,-0.25,color=NI,lw=1.2,label="events")
ax[2].axhline(mu_h,ls="--",c=GR,lw=1,label="background rate μ")
ax[2].set_xlabel("time"); ax[2].set_title("Hawkes: each event raises the chance of more",color="#1b2a3a")
ax[2].legend(loc="upper right",fontsize=9,frameon=False); ax[2].set_xlim(0,T)
fig.tight_layout(); fig.savefig(OUT+"pp_patterns.png",facecolor="white"); plt.close(fig)

# ---------- Figure 2: summary statistics ----------
rs=np.linspace(0.002,0.15,120); h=0.012
def stats(X):
    n=len(X); D=torus_d(X)[np.triu_indices(n,1)]
    K=np.array([2*(D<=r).sum() for r in rs])/(n*(n-1))
    L=np.sqrt(K/np.pi)-rs
    u=(rs[:,None]-D[None,:])/h; k=np.where(np.abs(u)<1,0.75*(1-u**2)/h,0)
    g=2*k.sum(1)/(n*(n-1))/(2*np.pi*rs)
    return L,g
lam=200
env=np.array([np.concatenate(stats(poisson(lam))) for _ in range(99)])
lo,hi=np.percentile(env,[2.5,97.5],axis=0)
Lc,gc=stats(thomas(14,14,0.02)[0]); Lr,gr=stats(matern2(420,0.045))
fig,ax=plt.subplots(1,2,figsize=(13,4.6))
m=len(rs)
for j,(name,ylab) in enumerate([("L(r) − r","L(r) − r"),("pair correlation g(r)","g(r)")]):
    a=ax[j]; a.fill_between(rs,lo[j*m:(j+1)*m],hi[j*m:(j+1)*m],color=LG,label="Poisson (95% envelope)")
    a.plot(rs,(Lc,gc)[j],c=OR,lw=2,label="clustered (Neyman–Scott)")
    a.plot(rs,(Lr,gr)[j],c=NI,lw=2,label="regular (hard-core)")
    a.axhline(0 if j==0 else 1,c=GR,lw=0.8,ls=":")
    a.set_xlabel("distance r"); a.set_ylabel(ylab); a.set_title(name,color="#1b2a3a")
ax[1].set_ylim(0,6); ax[0].legend(frameon=False,fontsize=10)
fig.tight_layout(); fig.savefig(OUT+"sumstats.png",facecolor="white"); plt.close(fig)

# ---------- Figure 3: SBI pipeline ----------
fig,ax=plt.subplots(figsize=(13,3.6)); ax.set_xlim(0,13); ax.set_ylim(0,3.6); ax.axis("off")
def box(x,y,w,t,c=NI,fc="white"):
    ax.add_patch(FancyBboxPatch((x,y),w,1.0,boxstyle="round,pad=0.08,rounding_size=0.15",ec=c,fc=fc,lw=1.8))
    ax.text(x+w/2,y+0.5,t,ha="center",va="center",fontsize=12,color="#1b2a3a")
def arr(x0,y0,x1,y1,c=GR): ax.annotate("",(x1,y1),(x0,y0),arrowprops=dict(arrowstyle="-|>",color=c,lw=1.6))
box(0.2,2.2,2.2,"draw parameters θ\nfrom the prior"); box(3.1,2.2,2.2,"simulate data x\nfrom the model")
box(6.0,2.2,2.6,"train a neural network\non many (θ, x) pairs"); box(9.4,2.2,3.3,"network approximates\np(θ | x) or p(x | θ)")
arr(2.45,2.7,3.05,2.7); arr(5.35,2.7,5.95,2.7); arr(8.65,2.7,9.35,2.7)
box(3.1,0.4,2.2,"observed data\nx_obs",c=OR); box(9.4,0.4,3.3,"posterior for θ\nwith uncertainty",c=OR,fc="#fbeee8")
arr(5.35,0.9,9.35,0.9,c=OR); arr(11.05,2.15,11.05,1.45)
ax.text(1.3,3.45,"training: done once, offline",color=GR,fontsize=11,ha="left")
ax.text(5.6,1.05,"inference: fast",color=OR,fontsize=11)
fig.savefig(OUT+"sbi_pipeline.png",facecolor="white",bbox_inches="tight"); plt.close(fig)

# ---------- Figure 4: ETAS catalogue ----------
T=365.0; mu=0.4; M0=2.5; b=1.0; B=b*np.log(10); alpha=1.7; K=0.18; c=0.01; p=1.2
def gr(n): return M0+rng.exponential(1/B,n)
def omori(n): u=rng.random(n); return c*((1-u)**(-1/(p-1))-1)
t0=rng.uniform(0,T,rng.poisson(mu*T)); m0=gr(len(t0))
t0=np.append(t0,180.0); m0=np.append(m0,6.1)
times=list(t0); mags=list(m0); gens=[0]*len(t0); i=0
while i<len(times):
    k=rng.poisson(K*np.exp(alpha*(mags[i]-M0)))
    if k:
        dt=omori(k); ok=times[i]+dt<T
        for t in times[i]+dt[ok]: times.append(t); mags.append(gr(1)[0]); gens.append(gens[i]+1)
    i+=1
times=np.array(times); mags=np.array(mags); gens=np.array(gens); o=np.argsort(times)
times,mags,gens=times[o],mags[o],gens[o]
fig,ax=plt.subplots(2,1,figsize=(13,6),sharex=True,gridspec_kw={"height_ratios":[1.4,1]})
bg=gens==0
ax[0].vlines(times[~bg],M0,mags[~bg],color=NI,lw=0.8,alpha=0.7,label="triggered (aftershocks)")
ax[0].vlines(times[bg],M0,mags[bg],color=OR,lw=1.2,label="background")
ax[0].set_ylabel("magnitude"); ax[0].set_ylim(M0,max(mags)+0.3); ax[0].legend(frameon=False,loc="upper left",fontsize=10)
ax[0].set_title(f"Simulated ETAS catalogue: {len(times)} events, {bg.sum()} background",color="#1b2a3a")
ax[1].step(times,np.arange(1,len(times)+1),c=NI,lw=1.6,where="post",label="all events")
ax[1].step(times[bg],np.arange(1,bg.sum()+1),c=OR,lw=1.6,where="post",label="background only")
ax[1].set_ylabel("cumulative count"); ax[1].set_xlabel("time (days)"); ax[1].legend(frameon=False,loc="upper left",fontsize=10)
ax[1].set_xlim(0,T)
fig.tight_layout(); fig.savefig(OUT+"etas.png",facecolor="white"); plt.close(fig)
print(len(times), bg.sum(), round(mags.max(),2))
