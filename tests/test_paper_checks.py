import hashlib
import json
import zipfile

import pandas as pd
import pytest
import yaml
from scripts import check_paper as checks


def test_training_format(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(checks, "ROOT", tmp_path)
    config = tmp_path / "pulsedb_afe/config/reference.yaml"
    config.parent.mkdir(parents=True)
    records = {}
    path = tmp_path / "demo.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name in ("sbp","dbp"):
            records["sha256_"+name] = hashlib.sha256(name.encode()).hexdigest()
            archive.writestr(f"pulsedb_ppgonly_resnet18_{name}.pt", name)
        archive.writestr("train_config.json", json.dumps(dict(deadline_epoch=1, n_gpus=2, lr=1e-6)))
    config.write_text(yaml.safe_dump({"model_record":records}))
    checks.inspect_training(path)
    assert "v3" in capsys.readouterr().out
    records["sha256_dbp"] = "wrong"
    config.write_text(yaml.safe_dump({"model_record":records}))
    with pytest.raises(ValueError, match="hash mismatch"):
        checks.inspect_training(path)


def test_paper_check_detects_difference(tmp_path):
    def write(folder, name, rows):
        path = tmp_path / folder
        path.mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(path/name, index=False)
    targets = ["SBP","DBP"]
    write("sweep","summary_macro.csv",[
        dict(target=t, mode="cf", cid="clean", mae=v, n_subjects=144)
        for t,v in zip(targets,[12.58,8.07])])
    write("p2_execution","hypotheses.csv",[
        dict(target=t, mode="calibration_free", param=p, level=10, ci95_hi=.909, n_subjects=458)
        for t in targets for p in ["snr_db","a","b","c","d","e"]])
    write("p3ar_analysis","ladder.csv",[
        dict(target=t,mode="cf",step=s,delta_mae=v,delta_hi=u,n_subjects=458)
        for t,v,u in zip(targets,[.949,1.047],[.753,.899]) for s in [3,6]])
    cells=[dict(target=targets[i%2],mode="cal" if i>1 else "cf",id=k,ci95_hi=1.025 if i==0 else .731,
                delta_pearson=-.0225,n_subjects=290)
           for i,k in enumerate(["A1","A2"]+[f"C{j}" for j in range(1,11)])]
    write("p3_analysis","hypotheses.csv",cells)
    assert checks.check_tables(tmp_path)
    cells[0]["ci95_hi"]=.95
    write("p3_analysis","hypotheses.csv",cells)
    assert not checks.check_tables(tmp_path)
