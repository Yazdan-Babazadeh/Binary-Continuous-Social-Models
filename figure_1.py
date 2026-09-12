"""Figure 1: climate-replicator binary-versus-continuous RIAE sweeps."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from climate_replicator import simulate_climate_replicator
from metrics import relative_l1_gap

OUTPUT_DIR=Path("figures")
BASE=dict(kappa=0.05,alpha_max=1.0,delta=1.0,beta_max=1.0)

def compare_parameter(parameter,values,critical_temperature):
    tg=np.zeros(len(values)); mg=np.zeros(len(values))
    for i,value in enumerate(values):
        p=BASE.copy(); p[parameter]=float(value)
        b=simulate_climate_replicator(**p,critical_temperature=critical_temperature,mode="binary")
        c=simulate_climate_replicator(**p,critical_temperature=critical_temperature,mode="continuous")
        bt=np.interp(c.time,b.time,b.temperature); bm=np.interp(c.time,b.time,b.mitigation)
        tg[i]=relative_l1_gap(c.time,c.temperature,bt,216.0)
        mg[i]=relative_l1_gap(c.time,c.mitigation,bm,216.0)
    return 100*tg,100*mg

def generate_figure():
    sweeps=[("kappa",np.linspace(0.01,0.10,10),r"$\kappa$"),
            ("alpha_max",np.linspace(0,2,10),r"$\alpha_{\max}$"),
            ("delta",np.linspace(0,2,10),r"$\delta$"),
            ("beta_max",np.linspace(0,2,10),r"$\beta_{\max}$")]
    fig,axes=plt.subplots(2,4,figsize=(18,7),constrained_layout=True)
    letters="ABCDEFGH"; panel=0; handles=None
    for n,(parameter,values,xlabel) in enumerate(sweeps):
        row=0 if n<2 else 1; col=(n%2)*2
        lt,lm=compare_parameter(parameter,values,2.0)
        ht,hm=compare_parameter(parameter,values,3.0)
        at,am=axes[row,col],axes[row,col+1]
        h1=at.plot(values,lt,marker="o",label=r"Low $T_c=2$")[0]
        h2=at.plot(values,ht,marker="*",markersize=10,label=r"High $T_c=3$")[0]
        am.plot(values,lm,marker="o"); am.plot(values,hm,marker="*",markersize=10)
        at.set_ylabel(r"RIAE of $T$ [%]"); am.set_ylabel(r"RIAE of $\langle m\rangle$ [%]")
        for ax in (at,am):
            ax.set_xlabel(xlabel); ax.grid(True,alpha=.3)
            ax.text(-.08,1.05,letters[panel],transform=ax.transAxes,fontweight="bold"); panel+=1
        handles=handles or [h1,h2]
    fig.suptitle("Coupled Climate–Replicator Social Model: Relative Integrated Absolute Error",fontweight="bold")
    fig.legend(handles,[r"Low $T_c=2$",r"High $T_c=3$"],loc="lower center",ncol=2,frameon=False)
    OUTPUT_DIR.mkdir(exist_ok=True); fig.savefig(OUTPUT_DIR/"figure_1_climate_replicator_riae.pdf",bbox_inches="tight")
    plt.show()

if __name__=="__main__": generate_figure()
