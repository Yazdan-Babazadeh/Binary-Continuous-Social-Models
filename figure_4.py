"""Figure 4: forest-FJ stochastic RIAE master sweep."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from forest_fj import simulate_forest_fj
from metrics import riae_by_larger_integral, riae_to_minus_one

OUTPUT_DIR=Path("figures")
BASE={"runaway_max":1.5,"social_rate":.05,"sensitivity":.35,"lambda0":.5,"growth_scale":.3,"loss_rate":.01}
SCENARIOS=[(.2,"F_c = 0.2"),(.8,"F_c = 0.8")]
SWEEPS={"runaway_max":np.linspace(1,2,10),"social_rate":np.linspace(.01,.10,10),
        "sensitivity":np.linspace(.2,1,9),"lambda0":np.linspace(.2,.8,7),
        "growth_scale":np.linspace(.1,.5,9),"loss_rate":np.linspace(0,.12,7)}

def paired_riae(parameters,critical_forest,seed):
    c=simulate_forest_fj(**parameters,critical_forest=critical_forest,mode="continuous",
                         seed=seed,stop_on_forest_convergence=True)
    end=c.time[-1]
    b=simulate_forest_fj(**parameters,critical_forest=critical_forest,mode="binary",
                         seed=seed,max_time=end,stop_on_forest_convergence=False)
    t=np.linspace(0,end,int(np.floor(end*50))+1)
    cf=np.interp(t,c.time,c.forest_fraction); bf=np.interp(t,b.time,b.forest_fraction)
    cx=np.interp(t,c.time,c.mean_opinion); bx=np.interp(t,b.time,b.mean_opinion)
    return riae_by_larger_integral(t,cf,bf,450.0),riae_to_minus_one(t,cx,bx,450.0)

def sweep(parameter,values,critical_forest,repetitions=20):
    fm=[]; fs=[]; xm=[]; xs=[]
    for j,value in enumerate(values):
        fv=[]; xv=[]
        for rep in range(repetitions):
            p=BASE.copy(); p[parameter]=float(value)
            a,b=paired_riae(p,critical_forest,8000+1000*j+rep); fv.append(a); xv.append(b)
        fv=np.asarray(fv); xv=np.asarray(xv)
        fm.append(np.nanmean(fv)); xm.append(np.nanmean(xv))
        nf=max(np.sum(~np.isnan(fv)),1); nx=max(np.sum(~np.isnan(xv)),1)
        fs.append(np.nanstd(fv,ddof=1)/np.sqrt(nf) if repetitions>1 else 0)
        xs.append(np.nanstd(xv,ddof=1)/np.sqrt(nx) if repetitions>1 else 0)
    return {"F_mean":np.asarray(fm),"F_sem":np.asarray(fs),"X_mean":np.asarray(xm),"X_sem":np.asarray(xs)}

def generate_figure(repetitions=20):
    labels={"runaway_max":r"$R_{\max}$","social_rate":r"$\Psi$","sensitivity":r"$A$",
            "lambda0":r"$\lambda_0$","growth_scale":r"$c$","loss_rate":r"$v$"}
    colors={"F_c = 0.2":"tab:blue","F_c = 0.8":"tab:orange"}; markers={"F_c = 0.2":"o","F_c = 0.8":"*"}
    fig=plt.figure(figsize=(20,16),constrained_layout=True); grid=fig.add_gridspec(3,2,wspace=.15,hspace=.18)
    seq=[]
    for i,(pname,values) in enumerate(SWEEPS.items()):
        row,col=divmod(i,2); sub=grid[row,col].subgridspec(1,2,wspace=.08)
        af=fig.add_subplot(sub[0,0]); ax=fig.add_subplot(sub[0,1]); seq.extend([af,ax])
        for fc,label in SCENARIOS:
            r=sweep(pname,values,fc,repetitions); style=markers[label]+"-"
            af.errorbar(values,r["F_mean"],yerr=r["F_sem"],fmt=style,capsize=3,color=colors[label])
            ax.errorbar(values,r["X_mean"],yerr=r["X_sem"],fmt=style,capsize=3,color=colors[label])
        af.set_xlabel(labels[pname]); ax.set_xlabel(labels[pname])
        af.set_ylabel(r"$\mathrm{RIAE}$ of $F$ [%]"); ax.set_ylabel(r"$\mathrm{RIAE}$ of $\langle X\rangle$ [%]")
        af.set_ylim(-1,10); ax.set_ylim(-1,100); af.grid(True,alpha=.4); ax.grid(True,alpha=.4)
    for i,axis in enumerate(seq):
        letter=chr(65+i); axis.text(-.10,1.05,f"({letter})",transform=axis.transAxes,fontweight="bold")
        if letter=="K": axis.set_ylim(-1,100)
    handles=[Line2D([0],[0],color=colors[l],marker=markers[l],linestyle="-",label=l) for _,l in SCENARIOS]
    fig.legend(handles=handles,loc="lower center",ncol=2,frameon=True,bbox_to_anchor=(.5,-.01))
    fig.suptitle("Coupled Forest–FJ Social Model: Relative Integrated Absolute Error",fontweight="bold")
    OUTPUT_DIR.mkdir(exist_ok=True); fig.savefig(OUTPUT_DIR/"figure_4_forest_fj_riae.pdf",bbox_inches="tight")
    plt.show()

if __name__=="__main__": generate_figure()
