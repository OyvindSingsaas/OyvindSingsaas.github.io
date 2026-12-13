"""Thumbnails for the Research overview cards (simulated or schematic). Run from the site folder: python3 _scripts/make_thumbnails.py"""
import numpy as np, matplotlib, sys
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
OUT=sys.argv[1] if len(sys.argv)>1 else "images/"
OR="#c2410c"; NI="#1f3a5f"; GR="#5b6b7c"; LG="#d9dee5"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":13,"axes.edgecolor":GR,"xtick.color":GR,"ytick.color":GR,
  "axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":100})
rng=np.random.default_rng(11)
W,H=8,5
def save(fig,name): fig.savefig(OUT+name,facecolor="white"); plt.close(fig)

# point processes: clustered pattern with hidden centres
fig,ax=plt.subplots(figsize=(W,H)); P=rng.random((14,2))*[1.6,1]
for p in P:
    Y=p+0.03*rng.standard_normal((rng.poisson(12),2)); ax.scatter(*Y.T,s=22,c=NI)
ax.scatter(*P.T,s=90,marker="x",c=OR,lw=2.5); ax.set_xlim(-0.05,1.65); ax.set_ylim(-0.05,1.05); ax.axis("off")
fig.tight_layout(pad=0.3); save(fig,"thumb_pp.png")

# summary statistics: pair correlation shapes
r=np.linspace(0.002,0.15,200)
gc=1+ (1/(4*np.pi*0.02**2*14))*np.exp(-r**2/(4*0.02**2))   # Thomas process g(r), kappa=14
gr=np.where(r<0.045,0,1+0.25*np.exp(-(r-0.05)/0.01)*(r>=0.045))
fig,ax=plt.subplots(figsize=(W,H))
ax.fill_between(r,0.85,1.15,color=LG); ax.plot(r,gc,c=OR,lw=3); ax.plot(r,gr,c=NI,lw=3)
ax.axhline(1,c=GR,lw=1,ls=":"); ax.set_ylim(0,5); ax.set_xlabel("distance r"); ax.set_ylabel("g(r)")
ax.text(0.03,4.2,"clustered",color=OR,fontsize=15); ax.text(0.10,0.45,"regular",color=NI,fontsize=15)
fig.tight_layout(); save(fig,"thumb_sumstats.png")

# SBI: compact pipeline
fig,ax=plt.subplots(figsize=(W,H)); ax.set_xlim(0,8); ax.set_ylim(0,5); ax.axis("off")
def box(x,y,w,t,c=NI,fc="white"):
    ax.add_patch(FancyBboxPatch((x,y),w,1.0,boxstyle="round,pad=0.08,rounding_size=0.15",ec=c,fc=fc,lw=2.2))
    ax.text(x+w/2,y+0.5,t,ha="center",va="center",fontsize=16,color="#1b2a3a")
def arr(x0,y0,x1,y1,c=GR): ax.annotate("",(x1,y1),(x0,y0),arrowprops=dict(arrowstyle="-|>",color=c,lw=2.2))
box(0.3,3.4,1.6,"θ"); box(3.2,3.4,1.6,"simulate"); box(6.1,3.4,1.6,"x")
box(3.0,1.85,2.0,"neural net"); box(2.6,0.3,2.8,"posterior p(θ | x)",c=OR,fc="#fbeee8")
arr(1.95,3.9,3.15,3.9); arr(4.85,3.9,6.05,3.9); arr(6.9,3.35,5.05,2.4); arr(1.1,3.35,2.95,2.4); arr(4.0,1.8,4.0,1.4,c=OR)
save(fig,"thumb_sbi.png")

# ETAS: magnitude-time with one big sequence
T=120; M0=2.5; B=np.log(10); al=1.7; K=0.18; c=0.01; p=1.2
t=list(rng.uniform(0,T,rng.poisson(0.5*T))); m=list(M0+rng.exponential(1/B,len(t))); g=[0]*len(t)
t.append(55.0); m.append(6.0); g.append(0); i=0
while i<len(t):
    k=rng.poisson(K*np.exp(al*(m[i]-M0)))
    if k:
        u=rng.random(k); dt=c*((1-u)**(-1/(p-1))-1)
        for s in t[i]+dt[t[i]+dt<T]: t.append(s); m.append(M0+rng.exponential(1/B)); g.append(1)
    i+=1
t,m,g=map(np.array,(t,m,g))
fig,ax=plt.subplots(figsize=(W,H))
ax.vlines(t[g==1],M0,m[g==1],color=NI,lw=1,alpha=0.75); ax.vlines(t[g==0],M0,m[g==0],color=OR,lw=1.8)
ax.set_ylim(M0,6.3); ax.set_xlim(0,T); ax.set_xlabel("time"); ax.set_ylabel("magnitude")
fig.tight_layout(); save(fig,"thumb_etas.png")
