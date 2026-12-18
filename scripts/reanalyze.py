"""Independent analysis of locally supplied assembled outputs, without a historical verification claim."""
import argparse
from pathlib import Path
from p3exec.p3ar_execute import derive_design
from pulsedb_afe.experiments.design import build_conditions
import pandas as pd
import yaml
from pulsedb_afe.analysis import metrics
from p2exec import p2_analyze
from p2plan.p2_plan import hypotheses
from p3exec import p3_analyze, p3a_analyze, p3ar_analyze
from p3exec import afe_bp_specification_v3_0 as spec

ROOT=Path(__file__).resolve().parents[1]
def plan():
    study=yaml.safe_load((ROOT/"pulsedb_afe/config/study.yaml").read_text())
    levels={t:{} for t in ("SBP","DBP")}
    for row in hypotheses(ROOT/"pulsedb_afe/spec/afe_bp_specification_v2_0.py",study["grids"]):
        levels[row["target"]][row["param"]]=row["level"]
    return levels

def run(stage, folder, out):
    if out.exists():
        raise FileExistsError(out)
    pred=pd.read_csv(folder/"predictions.csv")
    n,k={"p2":(458,37),"3b":(290,13),"3a":(458,51),"3ar":(458,51)}[stage]
    if (pred[["subject","cid"]].isna().any().any() or pred.subject.nunique()!=n
        or pred.cid.nunique()!=k or "clean" not in set(pred.cid)
        or not pred.groupby("subject").cid.nunique().eq(k).all()):
        raise ValueError(f"Expected {n} subjects with {k} conditions each")
    study=yaml.safe_load((ROOT/"pulsedb_afe/config/study.yaml").read_text())
    if stage=="p2":
        ids={c.cid for c in build_conditions(study)}
    elif stage=="3b":
        ids={c["cid"] for c in spec.CONDITIONS_3B}
    else:
        _,_,readout,reps=derive_design(spec.STAGE_3A,study["grids"],plan(),5)
        ids=set(reps)
    if set(pred.cid)!=ids:
        raise ValueError("Condition IDs differ from the study design")
    boot=dict(repetitions=2000,seed=20261014)
    if stage=="p2":
        result=p2_analyze.analyze(pred,dict(bootstrap=boot,hypotheses=plan()),metrics)
    elif stage=="3b":
        protocol=dict(bootstrap=boot,hypotheses=dict(families=spec.FAMILIES_3B),descriptive=spec.DESCRIPTIVE_3B)
        result=p3_analyze.analyze(pred,protocol,metrics,p2_analyze.categorize)
    else:
        mod=p3a_analyze if stage=="3a" else p3ar_analyze
        design={"readout":readout}
        result=mod.analyze(pred,design,metrics,boot["repetitions"],boot["seed"])
    tables={"summary_macro":result[1]}
    if stage in ("p2","3b"):
        tables.update(hypotheses=pd.DataFrame(result[5]),tolerance_table_descriptive=result[2])
        if stage=="3b":
            tables["descriptive_cells"]=pd.DataFrame(result[6])
    else:
        tables.update(singles=result[2],pairs=result[3],ladder=result[4])
    out.mkdir(parents=True,exist_ok=False)
    for name,table in tables.items():
        table.to_csv(out/(name+".csv"),index=False)
    print("Independent calculation only. Cohort identity and original manifests were not verified.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["p2","3b","3a","3ar"])
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.stage,a.folder,a.out)
