"""Vector plots. Inputs are the same CSV records used for numerical checks."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from recordings import FIG, LABELS, OUT

NAVY, ORANGE, GREEN, INK = "#163F65", "#BD490F", "#007B72", "#172F44"
GREY = "#47647A"
CMAP = LinearSegmentedColormap.from_list("freq", ["#F3F7F9","#91C6CC","#27778B","#0A3159"])
STYLE = {"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],"font.size":8,
         "text.color":INK, "axes.labelcolor":INK, "axes.spines.top":False,"axes.spines.right":False,
         "axes.axisbelow":True,"axes.edgecolor":"#9AB1BD","axes.linewidth":.6,
         "axes.labelpad":1.7, "xtick.major.pad":2, "ytick.major.pad":2,
         "xtick.major.size":2, "ytick.major.size":2, "xtick.color":GREY,"ytick.color":GREY,
         "grid.color":"#DBE5EB","grid.linewidth":.55,"pdf.fonttype":42,"legend.frameon":False}


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG/(name+".pdf"), metadata={"CreationDate": None})
    fig.savefig(FIG/(name+".png"), dpi=190)
    plt.close(fig)


def matrix(model):
    table = pd.read_csv(OUT/"confusions.csv")
    part = table[(table.model==model)&(table.subject==2)&(table.subset=="matched")].sort_values("true")
    assert list(part.label)==list(LABELS)
    count = part[[f"p{i}" for i in range(1,13)]].to_numpy()
    return count, 100*count/count.sum(1,keepdims=True)


def confusion():
    fig, axes = plt.subplots(1,2,figsize=(9.2,4.45),sharey=True)
    fig.subplots_adjust(left=.13, right=.99, bottom=.18, top=.88, wspace=.08)
    for ax, model, title in zip(axes,["personal","nested"],["Personal, fixed settings","Transfer, donor-selected"]):
        count, cm = matrix(model)
        ax.set_title(f"{title}    {count.trace()/count.sum():.1%}",color=NAVY,weight="bold",fontsize=11)
        ax.imshow(cm, cmap=CMAP, vmin=0, vmax=100, aspect="auto")
        for i,j in np.ndindex(cm.shape):
            if count[i,j]:
                text = f"{cm[i,j]:.0f}" if cm[i,j]>=1 else "<1"
                ax.text(j,i,text,ha="center",va="center",color="white" if cm[i,j]>47 else INK,
                        weight="bold" if i==j else "normal",fontsize=8)
        ax.set_xticks(range(12),range(1,13))
        ax.set_yticks(range(12),[f"{i}  {l}" for i,l in enumerate(LABELS,1)])
        ax.set_xlabel("Predicted movement ID",fontsize=9,labelpad=4)
    fig.text(.13,.025,"Subject 2, repetitions 2, 5 and 7. Each row is a true movement. Cells show percentages of windows. Blank cells are zero.",fontsize=9)
    save(fig,"Part2_Confusion")


def summary():
    f = pd.read_csv(OUT/"families.csv")
    p = pd.read_csv(OUT/"paired.csv")
    pop = pd.read_csv(OUT/"population.csv").query("subset=='matched'")
    seq = pop[pop.order=="ascending"].sort_values("k")
    mix = pd.read_csv(OUT/"order_stats.csv").query("subset=='matched'").sort_values("k")
    count, cm = matrix("nested")
    # Export the exact plotted values in long form.
    values = []
    def series(panel, name, xx, yy):
        values.extend((panel,name,i,float(v)) for i,v in zip(xx,yy))
    width, height = 510, 133
    fig = plt.figure(figsize=(width/72,height/72))
    def box(x,y,w,h):
        return fig.add_axes([x/width,y/height,w/width,h/height])
    def label(x,y,text,color=NAVY,size=8.8,bold=True):
        fig.text(x/width,y/height,text,ha="left",va="center",fontsize=size,color=color,
                 weight="bold" if bold else "normal")

    label(1,126,"A   Spatial similarity")
    label(123,126,"B   S2 transfer")
    label(240,126,"C   Accuracy (%)")
    label(373,126,"D   S27 accuracy (%)")
    label(1,113,"Within",GREEN,8.1)
    label(44,113,"Across users",ORANGE,8.1)
    label(123,113,"True rows (%)",GREY,8,False)
    label(240,113,"Personal",GREEN,8.1)
    label(293,113,"Transfer",ORANGE,8.1)
    label(373,113,"Ascending",NAVY,8.1)
    label(435,113,"Random",ORANGE,8.1)

    ax=box(32,26,73,77)
    ypos=np.arange(len(f))
    ax.hlines(ypos, f.across,f.within,color="#BCD1D6",lw=1.4)
    for name,color,marker in [("within",GREEN,"o"),("across",ORANGE,"s")]:
        ax.scatter(f[name],ypos,color=color,marker=marker,s=16,zorder=3)
        series("A",name,f.feature,f[name])
    ax.set_yticks(ypos,f.feature)
    ax.tick_params(axis="y",length=0)
    ax.set(ylim=(5.6,-.6),xlim=(0,1.04),xlabel="Mean Pearson r")
    ax.set_xticks([0,.5,1],["0","0.5","1"])
    ax.grid(axis="x")

    ax=box(132,26,77,77)
    image = ax.imshow(cm,cmap=CMAP,vmin=0,vmax=100,interpolation="nearest")
    bar = fig.colorbar(image,cax=box(215,26,4,77),ticks=[0,50,100])
    bar.ax.tick_params(labelsize=7.5,pad=1,length=1.5)
    bar.outline.set_linewidth(0.3)
    ax.set_xticks([0,3,7,11],[1,4,8,12])
    ax.set_yticks([0,3,7,11],[1,4,8,12])
    ax.set_xlabel("Predicted ID")
    for i in range(12):
        series("B",f"true_{i+1}",np.arange(1,13),cm[i])
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax=box(258,26,100,77)
    ax.vlines(p.subject,100*p.nested,100*p.personal,color="#B9CDD5",lw=.85)
    for name,color,marker in [("personal",GREEN,"o"),("nested",ORANGE,"s")]:
        ax.scatter(p.subject,p[name]*100,color=color,marker=marker,s=8,zorder=3)
        series("C",name,p.subject,p[name]*100)
    ax.set(xlim=(0,28),ylim=(0,100),xlabel="Held-out subject",yticks=[0,25,50,75,100])
    ax.set_xticks([1,7,14,21,27])
    ax.grid(axis="y")
    ax.axhline(100/12,color=GREY,ls=":",lw=.9)

    ax=box(390,26,116,77)
    for col in ["mean","min","max"]:
        series("D",col,mix.k,100*mix[col])
    series("D","ascending",seq.k,100*seq.accuracy)
    ax.fill_between(mix.k.to_numpy(),100*mix["min"].to_numpy(),100*mix["max"].to_numpy(),color="#F9E0CE")
    ax.plot(mix.k,100*mix["mean"],color=ORANGE,lw=1.25,ls="--")
    ax.plot(seq.k,100*seq.accuracy,color=NAVY,lw=1.1,marker="o",ms=2.3)
    ymax=int(5*np.ceil((100*pop.accuracy.max()+1)/5))
    ax.set(xlim=(.5,26.5),ylim=(0,ymax),xlabel="Training subjects",xticks=[1,5,10,15,20,26])
    ax.set_yticks(np.arange(0,ymax+1,5))
    ax.grid(axis="y")
    ax.axhline(100/12,color=GREY,ls=":",lw=.9)
    pd.DataFrame(values,columns=["panel","series","x","value"]).to_csv(OUT/"figure_data.csv",index=False)
    save(fig,"Part2_Generalization")


def magnitudes():
    f = pd.read_csv(OUT/"subject_medians.csv")
    fig, axes = plt.subplots(2,1,figsize=(9,4.7),sharex=True)
    fig.subplots_adjust(left=.065,right=.98,hspace=.27,bottom=.10,top=.93)
    for ax, name, title in zip(axes, ("MAV","nMAV"), ("Absolute amplitude (recorded units)","Relative amplitude (fraction)")):
        values=f[[f"{name}_{i}" for i in range(1,11)]].to_numpy().T
        im=ax.imshow(np.log10(values),aspect="auto",cmap=CMAP,interpolation="nearest")
        ax.set_title(title, loc="left", weight="bold",fontsize=10)
        ax.set_xticks(range(27),range(1,28))
        ax.set_yticks(range(10),range(1,11))
        ax.set_ylabel("Channel")
        fig.colorbar(im,ax=ax,aspect=16,pad=.02).set_label("log10 trial median")
    axes[1].set_xlabel("Subject")
    save(fig,"Part2_Amplitudes")


def draw():
    with plt.rc_context(STYLE):
        magnitudes()
        confusion()
        summary()
    return [str(p.name) for p in sorted(FIG.glob('Part2*.pdf'))]


if __name__=="__main__":
    print(draw())
