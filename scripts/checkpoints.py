"""Check both named files before loading. Optionally inspect metadata and prepare a private Zenodo staging copy."""
from pathlib import Path
import argparse, hashlib, yaml

def verify(folder):
    config=Path(__file__).resolve().parents[1]/"pulsedb_afe/config/reference.yaml"
    model=yaml.safe_load(config.read_text())["model_record"]
    files={}
    for target in ("sbp","dbp"):
        path=folder/f"pulsedb_ppgonly_resnet18_{target}.pt"
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing regular file {path.name}")
        actual=hashlib.sha256(path.read_bytes()).hexdigest()
        if actual!=model["sha256_"+target]:
            raise ValueError(f"Wrong SHA-256 for {path.name}")
        files[path]=actual
        print(target.upper(),actual)
    return files

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--inspect",action="store_true")
    p.add_argument("--stage",type=Path)
    a=p.parse_args()
    files=verify(a.folder)
    if a.inspect or a.stage:
        import torch
        for path in files:
            obj=torch.load(path,map_location="cpu",weights_only=True)
            print(path.name,"fields",sorted(obj))
            for key in ["target","epoch","input_channels","model_class"]:
                print(key,obj.get(key))
            cfg=obj.get("config",{})
            print("config keys",sorted(cfg))
            print({k:cfg[k] for k in ("seed","lr","batch_size","epochs","training_records","amp") if k in cfg})
            print("history length",len(obj.get("history",[])))
    if a.stage:
        a.stage.mkdir(mode=0o700,parents=True,exist_ok=False)
        for path,h in files.items():
            b=path.read_bytes()
            if hashlib.sha256(b).hexdigest()!=h:raise RuntimeError("Checkpoint changed")
            (a.stage/path.name).write_bytes(b)
        (a.stage/"SHA256SUMS").write_text("".join(f"{h}  {path.name}\n" for path,h in files.items()))
