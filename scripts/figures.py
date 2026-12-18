"""Rebuild study figures from local aggregate tables. No subject records required."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"SBP": "#19557e", "DBP": "#b34c20"}
NAMES = {"lpf_hz":"Low-pass (Hz)", "hpf_hz":"High-pass (Hz)", "snr_db":"Added SNR (dB)",
         "fs_hz":"Sampling (Hz)", "bits":"Relative bits", "clip_rel":"Relative clipping"}
plt.rcParams.update({"axes.spines.top":False, "axes.spines.right":False, "axes.titleweight":"bold",
                     "axes.titlelocation":"left", "pdf.fonttype":42, "font.size":10})

def require(ok, message):
    if not ok:
        raise ValueError(message)

def save(fig, out, name):
    out.mkdir(exist_ok=True, parents=True)
    for ext in ("pdf","png"):
        fig.savefig(out/f"{name}.{ext}", dpi=240, bbox_inches="tight")
    plt.close(fig)

def paper_flow(out):
    """Fixed aggregate counts transcribed from manuscript Figure 1."""
    rows = [
        ("1,385 candidate recordings", "1,385 candidate recordings"),
        ("5 pilots excluded", "805 outside pool (800 positions + 5 pilots)"),
        ("1,380 allocated", "580 available positions"),
        ("880 in screening order + 500 in reserve", "500 in reserve + 80 unscreened"),
        ("800 positions in batches 1–16", "538 assessed in batches 1–11"),
        ("80 unscreened in batches 17–18", "42 unopened"),
        ("796 assessed · 4 unassessed", "538 assessed"),
        ("338 ineligible", "248 ineligible"),
        ("277", "198"),
        ("52", "37"),
        ("9", "13"),
        ("458 eligible subjects", "290 eligible subjects"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9, 5.7))
    fig.subplots_adjust(wspace=.08, left=.02, right=.98, bottom=.02, top=.93)
    for k, (ax, title, color) in enumerate(zip(axes, ["Phase 2", "Stage 3B"], COLORS.values())):
        ax.axis("off")
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.text(.5, 1, title, ha="center", color=color, fontsize=15, weight="bold")
        for i, y in enumerate([.89, .70, .51]):
            ax.axhspan(y-.069, y+.069, color="#f0f4f7")
            for j in range(2):
                ax.text(.5, y+.025-.052*j, rows[2*i+j][k], ha="center",
                        va="center", weight="bold" if j==0 else "normal")
            ax.annotate("", xy=(.5,y-.124), xytext=(.5,y-.066),
                        arrowprops=dict(arrowstyle="->", color=color))
        ax.text(.5,.35,rows[6][k],ha="center")
        ax.text(.5,.29,rows[7][k],ha="center",weight="bold",color=color)
        for j, reason in enumerate(["Fewer than 52 eligible windows", "Single-window file",
                                    "Multiple surgical cases"]):
            ax.text(.07,.235-.05*j,reason)
            ax.text(.93,.235-.05*j,rows[8+j][k],ha="right")
        ax.axhspan(.003,.095,color=color)
        ax.text(.5,.05,rows[-1][k],ha="center",va="center",weight="bold",color="white",fontsize=12)
    save(fig,out,"fig1")

def condition_label(cid):
    key, _, value = str(cid).partition("=")
    names = {"lpf_hz":"LP", "hpf_hz":"HP", "lpf2_hz":"LP2", "fs_hz":"Sampling",
             "bits":"Relative bits", "snr_db":"SNR", "clip_rel":"Relative clip"}
    if key not in names or not value:
        return cid
    unit = " Hz" if key.endswith("_hz") else " dB" if key=="snr_db" else ""
    return f"{names[key]} {value}{unit}"

def flow(out, counts):
    screened, eligible, excluded, stopped, pool, enrolled, rejected, unopened = counts
    require(all(i>=0 for i in counts) and screened==eligible+excluded+stopped
            and pool==enrolled+rejected+unopened, "Cohort counts do not reconcile")
    fig,ax=plt.subplots(figsize=(8,4.2))
    ax.set(xlim=(0,2),ylim=(0,1))
    ax.axis("off")
    for x,title,lines,color in [
        (.49,"Phase 2",[f"{screened} screening positions",f"{screened-stopped} assessed · {stopped} unassessed",
                         f"{excluded} ineligible",f"{eligible} eligible"],COLORS["SBP"]),
        (1.51,"Stage 3B",[f"{pool} reserve and unscreened positions",f"{pool-unopened} assessed · {unopened} unopened",
                          f"{rejected} ineligible",f"{enrolled} eligible"],COLORS["DBP"])]:
        ax.text(x,.94,title,ha="center",weight="bold",color=color,fontsize=14)
        for y,label in zip([.79,.57,.35,.13],lines):
            ax.text(x,y,label,ha="center",va="center",color="white" if y==.13 else color,
                    bbox=dict(boxstyle="round,pad=.55",fc=color if y==.13 else "#f5f7fa",ec=color))
        for y in [.79]:
            ax.annotate("",xy=(x,y-.16),xytext=(x,y-.06),arrowprops=dict(arrowstyle="->",color=color))
        ax.plot([x-.31,x-.31,x-.15],[.51,.13,.13],color=color,lw=1)
        ax.plot([x-.31,x-.18],[.35,.35],color=color,lw=1)
    save(fig,out,"fig1")

def table(path,n,keys):
    d=pd.read_csv(path)
    require(not d.empty and d.n_subjects.eq(n).all() and set(d.target)==set(COLORS)
            and not d.duplicated(keys).any(),f"Unexpected cohort, targets or duplicate rows in {path}")
    return d

def interval(d, cols):
    a=d[list(cols)].to_numpy(float)
    require(np.isfinite(a).all() and (a[:,1]<=a[:,2]).all(),"Missing or inverted interval")
    return a.T

def forest(d,out,kind):
    corr=kind=="figS1"
    if kind=="fig2":
        require(len(d)==12 and d["mode"].isin(["cf","calibration_free"]).all() and
                all(set(d[d.target==t].param)==set(NAMES) for t in COLORS),"Expected 12 Phase 2 cells")
    else:
        ids=[f"C{i}" for i in range(1,11)] + ([] if corr else ["A1","A2"])
        require(set(ids)<=set(d.id),"Missing Stage 3B cells")
        d=d.set_index("id").loc[ids].reset_index()
        require(all(r.mode==("cal" if r.id.startswith("C") else "cf") for r in d.itertuples()),"Unexpected mode")
    cols=("delta_pearson","dpearson_lo","dpearson_hi") if corr else ("delta_mae","ci95_lo","ci95_hi")
    mid,lo,hi=interval(d,cols)
    fig,ax=plt.subplots(figsize=(8,5.5),layout="constrained")
    labels=[]
    for i,r in enumerate(d.itertuples()):
        color=COLORS[r.target]
        ax.hlines(i,lo[i],hi[i],color=color,lw=2)
        ax.plot(mid[i],i,"D" if not corr and getattr(r,"category","")=="inconclusive" else "o",color=color)
        labels.append(f"{getattr(r,'id','')}  {r.target}   {condition_label(r.cid)}".strip())
    ax.axvline(0,color=".6",lw=1)
    if not corr:
        ax.axvline(1,color=".3",ls="--")
    ax.set_yticks(range(len(labels)),labels)
    ax.invert_yaxis()
    ax.set_xlabel(("Change in within-subject Pearson r" if corr else "ΔMAE (mmHg)")+"  ·  95% paired intervals")
    ax.set_title({"fig2":"Phase 2   /   Calibration-free","fig3":"Stage 3B   /   C10 calibrated · A calibration-free","figS1":"Stage 3B   /   C10 tracking"}[kind])
    save(fig,out,kind)

def panels(d,out,ladder):
    grids=yaml.safe_load((ROOT/"pulsedb_afe/config/study.yaml").read_text())["grids"]
    items={"cf":"Calibration-free","cal":"One-point calibration"} if ladder else NAMES
    fig,axes=plt.subplots(1 if ladder else 3,2,figsize=(10,3.8 if ladder else 9),layout="constrained")
    for ax,(key,title) in zip(axes.flat,items.items()):
        levels=list(range(1,7)) if ladder else grids[key]
        for j,(target,color) in enumerate(COLORS.items()):
            group=d[(d.target==target)&(d["mode"]==(key if ladder else "cf"))]
            if not ladder:
                group=group[group.param==key]
            group=group.set_index("step" if ladder else "level")
            require(set(group.index)==set(levels) and group.index.is_unique,f"Check grid {target} {key}")
            mid,lo,hi=interval(group.loc[levels],("delta_mae","delta_lo","delta_hi"))
            x=np.arange(len(levels))+(j-.5)*.11
            ax.vlines(x,lo,hi,color=color)
            ax.plot(x,mid,"o-" if j==0 else "s-",ms=4,color=color,label=target)
        ax.axhline(1,ls="--",color=".35")
        ax.axhline(0,color=".75",lw=.8)
        ax.set_xticks(range(len(levels)),[f"{i:g}" for i in levels])
        ax.set(title=title,ylabel="ΔMAE (mmHg)",xlabel="Joint ladder step" if ladder else "Mild to severe")
    axes.flat[0].legend(frameon=False)
    save(fig,out,"fig4" if ladder else "figSA1")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("p1","p2","p3","ladder"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--flow",nargs=8,type=int,help="P2 positions, eligible, ineligible, unassessed, then 3B pool, eligible, ineligible, unopened")
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    if not any([a.flow,a.p1,a.p2,a.p3,a.ladder]):p.error("Supply at least one figure input")
    if a.flow:flow(a.out,a.flow)
    if a.p1:panels(table(a.p1,144,["target","mode","cid"]),a.out,False)
    if a.p2:forest(table(a.p2,458,["target","param"]),a.out,"fig2")
    if a.p3:
        d=table(a.p3,290,["id"])
        for name in ("fig3","figS1"):forest(d,a.out,name)
    if a.ladder:panels(table(a.ladder,458,["target","mode","step"]),a.out,True)
if __name__=="__main__":main()
