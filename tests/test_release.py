import numpy as np
import pandas as pd
import pytest
import yaml
from scripts import figures as f, checkpoints, reanalyze as r
from p3exec.p3ar_execute import make_recentred_class
from pulsedb_afe.afe import virtual_afe as va

def test_recentred():
    cfg=va.AFEConfig(fs_nominal=125,analog_order=1,analog_hp_hz=.1)
    x=39+np.sin(np.arange(3750)*.05)
    model=make_recentred_class(va)(cfg,39)
    original=va.VirtualAFE(cfg).process_context(x,slice(None))
    for _ in range(2):
        np.testing.assert_allclose(model.process_context(x,slice(None))-original,39)

def test_reject(tmp_path):
    (tmp_path/"pulsedb_ppgonly_resnet18_sbp.pt").write_bytes(b"wrong")
    with pytest.raises(ValueError,match="SHA-256"):checkpoints.verify(tmp_path)
    with pytest.raises(ValueError):f.flow(tmp_path,[1]*8)
    pd.DataFrame([dict(subject="demo",cid="clean")]).to_csv(tmp_path/"predictions.csv",index=False)
    with pytest.raises(ValueError):r.run("p2",tmp_path,tmp_path/"out")

def test_synthetic_figures(tmp_path):
    d=dict(delta_mae=.2,ci95_lo=-.1,ci95_hi=.5,delta_lo=-.1,delta_hi=.5,
           delta_pearson=-.1,dpearson_lo=-.2,dpearson_hi=0)
    def table(name,rows):
        path=tmp_path/name
        pd.DataFrame(rows).to_csv(path,index=False)
        return path
    p2=table("p2",[dict(d,target=t,param=p,cid=f"{p}={v}",mode="calibration_free",n_subjects=458)
                  for t,levels in r.plan().items() for p,v in levels.items()])
    p3=table("p3",[dict(d,**cell,n_subjects=290) for g in r.spec.FAMILIES_3B.values() for cell in g["cells"]])
    ladder=table("ladder",[dict(d,target=t,mode=m,step=i,n_subjects=458)
                 for t in f.COLORS for m in ["cf","cal"] for i in range(1,7)])
    grid=yaml.safe_load((f.ROOT/"pulsedb_afe/config/study.yaml").read_text())["grids"]
    phase1=table("p1",[dict(d,target=t,mode="cf",param=p,level=v,cid=f"{p}={v}",n_subjects=144)
                 for t in f.COLORS for p in f.NAMES for v in grid[p]])
    f.flow(tmp_path,[10,6,3,1,7,5,1,1])
    f.forest(f.table(p2,458,["target","param"]),tmp_path,"fig2")
    for kind in ["fig3","figS1"]:f.forest(f.table(p3,290,["id"]),tmp_path,kind)
    f.panels(f.table(ladder,458,["target","mode","step"]),tmp_path,True)
    f.panels(f.table(phase1,144,["target","mode","cid"]),tmp_path,False)
    assert len(list(tmp_path.glob("*.pdf")))==len(list(tmp_path.glob("*.png")))==6

@pytest.mark.parametrize("stage",["p2","3b","3a","3ar"])
def test_analysis_functions(stage):
    study=yaml.safe_load((f.ROOT/"pulsedb_afe/config/study.yaml").read_text())
    if stage=="p2":
        cells=[vars(c) for c in r.build_conditions(study)]
    elif stage=="3b":
        cells=r.spec.CONDITIONS_3B
    else:
        _,_,readout,reps=r.derive_design(r.spec.STAGE_3A,study["grids"],r.plan(),5)
        assert len(reps)==51 and sum(reps.values())==143
        cells=[dict(cid=c,param="mixed",level=0) for c in reps]
    rows=[]
    for c in cells:
        for i in range(4):
            for j in range(5):
                rows.append(dict(cid=c["cid"],param=c["param"],level=c["level"],rep=0,
                    subject=f"demo{i}",role="cal" if j==0 else "query",SBP_true=110+i+j,
                    DBP_true=70+i+j,SBP_hat=115+2*j,DBP_hat=72+2*j))
    pred=pd.DataFrame(rows)
    boot=dict(repetitions=20,seed=12)
    if stage=="p2":
        result=r.p2_analyze.analyze(pred,dict(bootstrap=boot,hypotheses=r.plan()),r.metrics)
        assert len(result[5])==12
    elif stage=="3b":
        protocol=dict(bootstrap=boot,hypotheses=dict(families=r.spec.FAMILIES_3B),descriptive=r.spec.DESCRIPTIVE_3B)
        result=r.p3_analyze.analyze(pred,protocol,r.metrics,r.p2_analyze.categorize)
        assert len(result[5])==12 and len(result[6])==4
    else:
        mod=r.p3ar_analyze if stage=="3ar" else r.p3a_analyze
        result=mod.analyze(pred,dict(readout=readout),r.metrics,20,12)
        assert len(result[4])==24
    assert np.allclose(result[1].delta_mae,0)

def test_paper_flow_and_labels(tmp_path):
    f.paper_flow(tmp_path)
    assert (tmp_path/"fig1.pdf").stat().st_size > 0
    assert f.condition_label("lpf2_hz=6") == "LP2 6 Hz"
    assert f.condition_label("snr_db=10") == "SNR 10 dB"
