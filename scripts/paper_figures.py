"""Locate the four aggregate tables under one private runs directory and draw six figures."""
import argparse
from pathlib import Path
from scripts import figures as f

def one(root, directory, name):
    hits=list((root/directory).rglob(name))
    if len(hits)!=1:
        raise ValueError(f"{directory} has {len(hits)} files named {name}. Select inputs with scripts.figures.")
    return hits[0]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    if a.out.exists():p.error("Use a new output directory")
    sweep=f.table(a.runs/"sweep/summary_macro.csv",144,["target","mode","cid"])
    phase2=f.table(one(a.runs,"p2_execution","hypotheses.csv"),458,["target","param"])
    stage3=f.table(one(a.runs,"p3_analysis","hypotheses.csv"),290,["id"])
    ladder=f.table(one(a.runs,"p3ar_analysis","ladder.csv"),458,["target","mode","step"])
    # Aggregate flow totals transcribed from manuscript Figure 1, not recalculated from subjects.
    f.paper_flow(a.out)
    f.forest(phase2,a.out,"fig2")
    f.forest(stage3,a.out,"fig3")
    f.panels(ladder,a.out,True)
    f.panels(sweep,a.out,False)
    f.forest(stage3,a.out,"figS1")
    print("Six figure pairs written to",a.out)
if __name__=="__main__":main()
