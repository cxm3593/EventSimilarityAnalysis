"""Scientific figure previews based only on the extracted evidence tables."""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

INK, GRID = "#192b3c", "#dce3e9"
styles = {"adjacent": ("Adjacent real turns", "#616773", "D", (0,(3,2))),
          "v2e": ("v2e vs real", "#006EAD", "o", "-"),
          "v2ce": ("V2CE vs real", "#C24A13", "s", "-")}
mpl.rcParams.update({"font.family":"DejaVu Sans", "font.size":10,
                     "text.color":INK, "axes.labelcolor":INK, "axes.edgecolor":"#acbac5",
                     "xtick.color":INK, "ytick.color":INK, "xtick.major.size":0,
                     "ytick.major.size":0, "xtick.major.pad":5, "ytick.major.pad":6,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.linewidth":0.65,"axes.axisbelow":True,
                     "svg.fonttype":"none","svg.hashsalt":"esa20261223","savefig.dpi":250})
recs = ["F1","F2","F3","F4","F5"]


def legend(fig, lines=True):
    h = [Line2D([],[],color=c,marker=shape,markerfacecolor=c,
                linewidth=1.45,ls=ls if lines else "None", markersize=5.3,
                label=label) for label,c,shape,ls in styles.values()]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(.51,1.00), ncol=3,
               frameon=False, handlelength=2 if lines else 1, handletextpad=.6,
               columnspacing=2.6, fontsize=10.5)


def save(fig, out, name):
    fig.savefig(out / (name+".png"),facecolor="white")
    fig.savefig(out / (name+".svg"),facecolor="white",metadata={"Date":None})
    plt.close(fig)


def render(out, scores, phases):
    values = {(r["recording"], r["metric"]):r for r in scores}
    fig,axs=plt.subplots(2,2,figsize=(8.55,5.85))
    fig.subplots_adjust(left=.080, right=.984, bottom=.062, top=.865, hspace=.47, wspace=.23)
    legend(fig)
    specs=[("mmd_rbf75","(a)  MMD, 75 px kernel",.21,.05,"%.2f"),
           ("swd","(b)  SWD, scaled pixels",36,10,"%.0f"),
           ("mmd_rbf15","(c)  MMD, 15 px kernel",.11,.025,"%.3f"),
           ("mmd_rbf03","(d)  MMD, 3 px kernel",.030,.01,"%.2f")]
    for ax,(m,label,top,step,fmt) in zip(axs.flat,specs):
        ax.set_title(label,loc="left",fontsize=11,pad=7,fontweight="normal")
        ax.set_yticks([i*step for i in range(int(top/step+1e-6)+1)])
        ax.set_ylim(-.022*top,top)
        ax.yaxis.set_major_formatter(FormatStrFormatter(fmt))
        ax.set_xlim(-.35,4.35)
        ax.set_xticks(range(5),recs)
        ax.grid(axis="y",color=GRID,lw=.65)
        for shift,(key,(_,c,marker,ls)) in zip([-.095,0,.095],styles.items()):
            x=[i+shift for i in range(5)]
            def vals(extra=""):
                return [float(values[f,m][key+extra]) for f in recs]
            y=vals()
            ax.vlines(x,vals("_min"),vals("_max"),lw=1.5,color=c,alpha=.69,zorder=2)
            for yedge in [vals("_max"),vals("_min")]:
                ax.plot(x,yedge,ls="None",marker="_",color=c,ms=4,mew=.85,alpha=.83,zorder=2)
            ax.plot(x,y,linestyle=ls,marker=marker,ms=5.4,mec="white",mew=.55,
                    color=c,lw=1.45,zorder=4,clip_on=False)
    save(fig,out,"distances")

    eq={(r["recording"],r["metric"],r["source"]):float(r["equivalent_deg"]) for r in phases}
    fig,axes=plt.subplots(1,2,figsize=(8.55,3.6))
    fig.subplots_adjust(left=.062,right=.982,bottom=.192,top=.76,wspace=.19)
    legend(fig,lines=False)
    for ax,m,title in zip(axes,("mmd_rbf75","swd"),("(a)  MMD, 75 px kernel","(b)  SWD")):
        ax.set_title(title,loc="left",fontsize=11,pad=9,fontweight="normal")
        ax.set_xlim(-.5,20.65)
        ax.set_ylim(4.53,-.54)
        ax.set_yticks(range(5),recs)
        ax.set_xticks([0,5,10,15,20],[str(i)+"°" for i in (0,5,10,15,20)])
        ax.grid(axis="y",lw=.6,color=GRID)
        ax.axvline(10,color="#818a94",lw=1,ls=(0,(3,2)),zorder=1)
        for i,f in enumerate(recs):
            for key,(_,c,marker,_) in styles.items():
                x=eq[f,m,key]
                ax.plot(x,i,marker=marker,color=c,ls="None",ms=5.6,zorder=3,clip_on=False)
                spread = {"adjacent":-3, "v2e":3}.get(key,0) if m=="mmd_rbf75" and f=="F2" else 0
                ax.annotate(f"{x:.1f}°",(x,i),xytext=(spread,6),textcoords="offset points",
                            fontsize=8.7,color=c,ha="center",va="bottom",
                            bbox=dict(boxstyle="square,pad=.04",fc="white",ec="none"),zorder=4)
    fig.text(.51,.045,"Equivalent rotation on the measured phase curve",ha="center",fontsize=10.5)
    save(fig,out,"phase")


if __name__=="__main__":
    dest=Path(__file__).resolve().parent / "data"
    def read(name):
        with (dest / (name+".csv")).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    render(dest,read("distances"),read("phase_equivalents"))
