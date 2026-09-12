"""Figure 3: forest-replicator binary-versus-continuous category sweeps."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from forest_replicator import run_two_phase
from metrics import relative_l1_gap

OUTPUT_DIR=Path("figures")
BASE=dict(s=.1,r0=1.0,v=.01,h=.01,c=.3,k=5.0,b=0.0)
SWEEPS={"s":np.linspace(.01,.10,10),"r0":np.linspace(.1,2,10),
        "v":np.linspace(0,.12,7),"h":np.linspace(0,.10,10),
        "c":np.linspace(.1,.5,9),"k":np.linspace(1,8,8)}

def compare(parameter,values):
    fg=[]; mg=[]
    for value in values:
        p=BASE.copy(); p[parameter]=float(value)
        b=run_two_phase(2,p); c=run_two_phase(10,p)
        bf=np.interp(c.time,b.time,b.forest_fraction); bm=np.interp(c.time,b.time,b.mean_belief)
        fg.append(100*relative_l1_gap(c.time,c.forest_fraction,bf,300.0))
        mg.append(100*relative_l1_gap(c.time,c.mean_belief,bm,300.0))
    return np.asarray(fg),np.asarray(mg)

def generate_figure():
    labels={"s":"s","r0":r"$r_0$","v":"v","h":"h","c":"c","k":"k"}
    fig,axes=plt.subplots(3,4,figsize=(18,12),constrained_layout=True)
    letters="ABCDEFGHIJKL"; panel=0
    for i,(pname,values) in enumerate(SWEEPS.items()):
        row,colpair=divmod(i,2); col=2*colpair
        fg,mg=compare(pname,values); af,am=axes[row,col],axes[row,col+1]
        af.plot(values,fg,marker="o"); am.plot(values,mg,marker="o")
        af.set_ylabel("Relative L1 gap of F [%]"); am.set_ylabel(r"Relative L1 gap of $\langle m\rangle$ [%]")
        for ax in (af,am):
            ax.set_xlabel(labels[pname]); ax.grid(True,alpha=.3)
            ax.text(-.10,1.05,letters[panel],transform=ax.transAxes,fontweight="bold"); panel+=1
    fig.suptitle("Coupled Forest–Replicator Social Model: Binary vs Continuous Categories",fontweight="bold")
    OUTPUT_DIR.mkdir(exist_ok=True); fig.savefig(OUTPUT_DIR/"figure_3_forest_replicator_riae.pdf",bbox_inches="tight")
    plt.show()

if __name__=="__main__": generate_figure()
