"""Figure 2: climate-FJ stochastic binary-versus-continuous RIAE sweeps."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from climate_fj import simulate_climate_fj
from metrics import relative_l1_gap

OUTPUT_DIR=Path("figures")
BASE={"private_offset":0.778,"runaway_max":1.37,"social_rate":0.07,
      "sensitivity":0.35,"runaway_steepness":5.7,"lambda0":0.5}
SWEEPS={"lambda0":np.linspace(.2,.8,10),"runaway_max":np.linspace(1,2,10),
        "social_rate":np.linspace(.01,.1,10),"sensitivity":np.linspace(.2,1,10)}

def paired_riae(parameters,tc,seed):
    c=simulate_climate_fj(**parameters,collapse_temperature=tc,mode="continuous",seed=seed)
    b=simulate_climate_fj(**parameters,collapse_temperature=tc,mode="binary",seed=seed)
    bt=np.interp(c.time,b.time,b.temperature); bx=np.interp(c.time,b.time,b.mean_opinion)
    return (relative_l1_gap(c.time,c.temperature,bt,216.0),
            relative_l1_gap(c.time,bx,c.mean_opinion,216.0))

def sweep(parameter,values,tc,repetitions=10):
    tm=[]; ts=[]; xm=[]; xs=[]
    for j,value in enumerate(values):
        tv=[]; xv=[]
        for rep in range(repetitions):
            p=BASE.copy(); p[parameter]=float(value)
            a,b=paired_riae(p,tc,10000+1000*j+rep); tv.append(a); xv.append(b)
        tv=np.asarray(tv); xv=np.asarray(xv)
        tm.append(100*tv.mean()); xm.append(100*xv.mean())
        ts.append(100*tv.std(ddof=1)/np.sqrt(repetitions) if repetitions>1 else 0)
        xs.append(100*xv.std(ddof=1)/np.sqrt(repetitions) if repetitions>1 else 0)
    return np.asarray(tm),np.asarray(ts),np.asarray(xm),np.asarray(xs)

def generate_figure(repetitions=10):
    order=["lambda0","runaway_max","social_rate","sensitivity"]
    labels={"lambda0":r"$\lambda_0$","runaway_max":r"$R_{\max}$","social_rate":r"$\Psi$","sensitivity":"A"}
    colors={2.0:"tab:blue",3.0:"tab:orange"}; markers={2.0:"o",3.0:"*"}
    fig=plt.figure(figsize=(18,12)); outer=fig.add_gridspec(2,2,wspace=.15,hspace=.25)
    letters="ABCDEFGH"; panel=0; handles=names=None
    for i,pname in enumerate(order):
        row,col=divmod(i,2); inner=outer[row,col].subgridspec(1,2,wspace=.25)
        at=fig.add_subplot(inner[0,0]); ax=fig.add_subplot(inner[0,1]); vals=SWEEPS[pname]
        for tc in (2.0,3.0):
            tm,ts,xm,xs=sweep(pname,vals,tc,repetitions)
            at.errorbar(vals,tm,yerr=ts,fmt=markers[tc],capsize=3,color=colors[tc],label=fr"$T_c={tc:g}$")
            ax.errorbar(vals,xm,yerr=xs,fmt=markers[tc],capsize=3,color=colors[tc])
        if handles is None: handles,names=at.get_legend_handles_labels()
        for axis,ylabel in ((at,"RIAE of T [%]"),(ax,"RIAE of <m> [%]")):
            axis.set_xlabel(labels[pname]); axis.set_ylabel(ylabel); axis.grid(True,alpha=.3)
            axis.text(-.12,1.08,letters[panel],transform=axis.transAxes,fontweight="bold"); panel+=1
        at.set_ylim(0,30); ax.set_ylim(0,100)
    fig.suptitle("Coupled Climate–FJ Social Model: Relative Integrated Absolute Error",fontweight="bold")
    fig.legend(handles,names,loc="lower center",ncol=2); fig.subplots_adjust(bottom=.10)
    OUTPUT_DIR.mkdir(exist_ok=True); fig.savefig(OUTPUT_DIR/"figure_2_climate_fj_riae.pdf",bbox_inches="tight")
    plt.show()

if __name__=="__main__": generate_figure()
