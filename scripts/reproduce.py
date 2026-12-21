"""Generate study figures locally from PulseDB and frozen checkpoints."""
import argparse
from collections import Counter
from copy import deepcopy
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS

from p3plan import p3_make_order as order

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "pulsedb_afe"
ORDER_3B = "402b939c263dad61a20f2f5621e223c06ea14e14ad428e2e57bec8a924f1b3cd"


def require(test, why):
    if not test:
        raise ValueError(why)


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def orders(candidates, pilots=None, pool=None):
    """Use a local candidate list after exclusions, or the full set and five pilots."""
    import numpy as np
    from p2plan import p2_allocate as alloc
    require(bool(pilots) != bool(pool), "Choose either --pilots or --pool")
    if pilots:
        ids = [p.stem for p in candidates.glob("p??????.mat")]
        require(len(ids) == 1385, "Expected 1385 candidate names")
        require(digest(pilots) == order.EXPECTED["pilots.txt"], "Pilot list differs")
        excluded = pilots.read_text().splitlines()
        a = alloc.allocate(ids, pilots=excluded)
        reserve, screening = a["reserve"], a["screening"]
    else:
        # Same PCG64 allocation for a pool with the five exclusions already applied.
        ids = sorted(alloc.normalise(pool.read_text().splitlines()))
        require(len(ids) == 1380, "Expected 1380 unique post-exclusion IDs")
        keys = np.random.Generator(np.random.PCG64(20261116)).bit_generator.random_raw(len(ids))
        perm = [ids[i] for i in np.argsort(keys, kind="stable")]
        reserve, screening = perm[:500], perm[500:]
        excluded = []
    for seq, name in [(screening, "screening_order.txt"), (reserve, "reserve_ids.txt")]:
        require(order.list_sha256(seq) == order.EXPECTED[name], "Phase 2 allocation differs")
    later_order = order.make_order(reserve, screening, excluded)["order"]
    require(order.list_sha256(later_order) == ORDER_3B, "Stage 3B allocation differs")
    return screening, later_order


def screening_code():
    from p2screen import p2_screen_v1_1 as screen
    return screen,screen.Code(str(ROOT/'p2plan'),str(PKG))

def design(stage,code):
    import yaml
    from pulsedb_afe.experiments import sweep,design as D
    from p3exec import afe_bp_specification_v3_0 as spec
    from scripts.reanalyze import plan
    from pulsedb_afe.afe import virtual_afe as va
    from p3exec import p3ar_execute as ar, p3a_execute as aa
    cfg=yaml.safe_load((PKG/'config/reference.yaml').read_text())
    study=yaml.safe_load((PKG/'config/study.yaml').read_text())
    study['afe']['seed_mode']='spec_literal'
    params=code.pipeline.PipelineParams()
    ex=NS(cfg=cfg,study=study,params=params,sos=code.digital_filter.make_bandpass_sos(params.fs),
          sweep=sweep,design=D,conditions=D.build_conditions(study))
    if stage=='3b':
        ex.study1,ex.study2=deepcopy(study),deepcopy(study)
        for st,key in [(ex.study1,'study_1_first_order'),(ex.study2,'study_2_second_order')]:
            for path,value in spec.STUDY_OVERRIDES_3B[key].items():
                group,k=path.split('.')
                st[group][k]=value
        ex.rename=spec.STUDY_OVERRIDES_3B['second_order_cids_renamed']
        ex.c1,ex.c2=[D.Condition('clean','clean',None,1)],[D.Condition('clean','clean',None,1)]
        for row in spec.CONDITIONS_3B:
            if row['cid']=='clean':
                continue
            p,v=row['param'],row['level']
            dest=ex.c2 if row['filter_order']==2 else ex.c1
            dest.append(D.Condition(f'{p}={v:g}',p,v,5 if p=='snr_db' else 1))
    elif stage in ('3a','3ar'):
        mod=aa if stage=='3a' else ar
        singles,combos,_,reps=mod.derive_design(spec.STAGE_3A,study['grids'],plan(),5)
        ex.combos={k:[D.Condition(cid,p,v,1) for cid,p,v in parts] for k,parts in combos.items()}
        ex.conditions=[D.Condition('clean','clean',None,1)]
        ex.conditions.extend(D.Condition(k,p,v,reps[k]) for k,(p,v) in singles.items())
        ex.conditions.extend(D.Condition(k,'combo',None,reps[k]) for k in combos)
        ex.rows_per_subject=sum(c.n_reps for c in ex.conditions)*52
        ex.orig_make_afe=D.make_afe
        ex.AFEConfig,ex.VirtualAFE=va.AFEConfig,va.VirtualAFE
        ex.RecentredAFE=ar.make_recentred_class(va)
        ex.recentred=[k for k,parts in ex.combos.items() if any(c.param=='hpf_hz' for c in parts)]
        ex.combo_factory=mod.Exec3A.make_afe.__get__(ex)
    return ex

def subject(stage,V,code,ex,pred,path,sid,n):
    from p2exec import p2_execute as E
    from p3exec import p3_execute,p3a_execute,p3ar_execute
    args=V,code,ex,pred,str(path),sid,n
    if stage=='p2':
        return E.run_subject(*args)[0]
    mod={'3b':p3_execute,'3a':p3a_execute,'3ar':p3ar_execute}[stage]
    old=ex.sweep.make_afe
    try:
        if stage in ('3a','3ar'):
            ex.sweep.make_afe=ex.combo_factory
        return mod.run_subject(E,*args)[0]
    finally:
        ex.sweep.make_afe=old

def synthetic():
    import numpy as np
    from p2screen import p2_screen_synth as synth
    V,code=screening_code()
    with tempfile.TemporaryDirectory() as tmp:
        sid='p999999'
        path=Path(tmp)/(sid+'.mat')
        synth.write_subject_h5(path,synth.make_subject(sid,56))
        r=V.screen_file(str(path),code,52)
        require(r['status']==V.ELIGIBLE,'Synthetic eligibility failed')
        predictions={k:lambda x:np.mean(x,axis=1) for k in ['SBP','DBP']}
        baseline={}
        for stage,nc in [('p2',37),('3b',13),('3a',51),('3ar',51)]:
            ex=design(stage,code)
            rows=subject(stage,V,code,ex,predictions,path,sid,r['n_eligible_windows'])
            require(len(set(row[0] for row in rows))==nc,'Wrong number of conditions')
            for row in rows:
                key=tuple(row[:7])
                if stage=='p2':
                    baseline[key]=row[10:12]
                if stage in ('3a','3ar') and row[0] not in ex.combos:
                    require(key in baseline and baseline[key]==row[10:12],'Clean/single mismatch')
            print('PASS synthetic',stage,nc,'conditions',len(rows),'rows',flush=True)

def cohort_digest(stage,ids):
    from p2exec import p2_execute
    from p3exec import p3_execute
    expected=(p2_execute if stage=='p2' else p3_execute).EXPECTED
    require(order.list_sha256(ids)==expected['selected_cohort_sha256'],'Cohort mismatch')

def counts(stage,states,seq):
    from p2screen import p2_screen_v1_1 as v
    from p2plan import p2_rules
    labels=[v.ELIGIBLE,v.INELIGIBLE_FEW,v.INELIGIBLE_SINGLE,p2_rules.EXCLUDE_MULTIPLE_CASES]
    c=Counter(states)
    require(set(c)<=set(labels),'Unresolved outcome')
    n,target=(796,458) if stage=='p2' else (538,290)
    require(len(states)==n and c[v.ELIGIBLE]==target and states[-1]==v.ELIGIBLE,'Unexpected stopping point')
    cohort_digest(stage,[s for s,k in zip(seq,states) if k==v.ELIGIBLE])
    return dict(zip(('eligible','few','single','multiple'),[c[k] for k in labels]),assessed=len(states),pool=len(seq))

def render_flow(out,stats):
    from scripts.figures import plt,COLORS,save
    a,b=stats
    stop=order.N_SCREENED_P2
    tail=a['pool']-stop
    reserve=b['pool']-tail
    total=stop+b['pool']+order.N_PILOTS
    rows=[
        (f'{total:,} candidate recordings',)*2,
        (f'{order.N_PILOTS} pilots excluded',f"{stop+order.N_PILOTS} outside pool ({stop} positions + {order.N_PILOTS} pilots)"),
        (f'{total-order.N_PILOTS:,} allocated',f"{b['pool']} available positions"),
        (f"{a['pool']} in screening order + {reserve} in reserve",f"{reserve} in reserve + {tail} unscreened"),
        (f'{stop} positions in batches 1–{(stop+49)//50}',f"{b['assessed']} assessed in batches 1–{(b['assessed']+49)//50}"),
        (f"{tail} unscreened in batches {1+stop//50}–{(a['pool']+49)//50}",f"{b['pool']-b['assessed']} unopened"),
        (f"{a['assessed']} assessed · {stop-a['assessed']} unassessed",f"{b['assessed']} assessed"),
        tuple(f"{x['assessed']-x['eligible']} ineligible" for x in stats),
        *[tuple(str(x[k]) for x in stats) for k in ('few','single','multiple')],
        tuple(f"{x['eligible']} eligible subjects" for x in stats)]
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
def phase1(d,out,smoke):
    import pandas as pd
    import numpy as np
    import h5py
    from scripts.checkpoints import verify
    from pulsedb_afe.tools.check_subject_overlap import person_id, read_subject_field
    def run(*cmd):
        with (out/'private.log').open('a') as log:
            subprocess.run([sys.executable,'-B',*map(str,cmd)],stdout=log,stderr=subprocess.STDOUT,check=True)
    require(d.first.is_dir(),'Missing first cohort')
    data=out/'inputs'
    models=data/'pulsedb_outputs'
    models.mkdir(parents=True)
    for path in verify(d.models):
        shutil.copyfile(path,models/path.name)
    info=d.work/'VitalDB_CalFree_Test_Info.mat'
    subset=d.work/'VitalDB_CalFree_Test_Subset.mat'
    run('pulsedb_v2_make_file_list_FAST.py',info,'--output-dir',data,'--segments-dir',d.first)
    sel=data/'selected_segments.csv'
    rows=pd.read_csv(sel)
    names=[person_id(s) for s in read_subject_field(subset)]
    require(names==list(rows.Subj_Name.map(person_id)) and len(set(names))==144,'Subset/Info alignment failed')
    require(list(rows.subset_row_0based)==list(range(len(names))),'Row numbers differ')
    require(list(rows.subject_filename)==[s+'.mat' for s in names],'Subject filenames differ')
    require(not set(names).intersection(map(person_id,read_subject_field(d.work/'VitalDB_Train_Subset.mat'))),'Training overlap')
    with h5py.File(subset) as f:
        labels={k+'_true':np.asarray(f['Subset/'+k],dtype=np.float32).squeeze() for k in ['SBP','DBP']}
    require(all(v.shape==(len(names),) for v in labels.values()),'Label length')
    # The sweep only needs labels. This is not a historical E0 prediction file.
    pd.DataFrame(labels).to_csv(models/'e0_predictions.csv',index_label='record_index',float_format='%.17g')
    for s in set(names):
        p=d.first/(s+'.mat')
        require(p.is_file() and not p.is_symlink() and p.stat().st_nlink==1,'Missing or redirected recording')
    (data/'PulseDB_Vital_selected').symlink_to(d.first.resolve(),target_is_directory=True)
    limit=['--max-subjects','2'] if smoke else []
    run('PulseDB_v2_context_audit.py','--segments-dir',d.first,'--selection-csv',sel,
        '--verify-all','--out-dir',data/'PulseDB_v2_context_audit_full',*limit)
    if not smoke:
        from pulsedb_afe.experiments.reference_validation import build_eligible
        context=data/'PulseDB_v2_context_audit_full'
        eligible,_=build_eligible(context/'context_eligibility_manifest.csv',context/'context_reconstruction_check.csv',1e-3)
        require(len(eligible)==43733 and eligible.subject_filename.nunique()==144,'Unexpected eligibility')
    run('-m','pulsedb_afe.experiments.sweep','--data-dir',data,'--out-dir',out/'sweep',*limit)
    run('-m','pulsedb_afe.analysis.summarize','--run-dir',out/'sweep')
    frame=pd.read_csv(out/'sweep/summary_macro.csv')
    require(frame.n_subjects.eq(2 if smoke else 144).all() and frame.cid.nunique()==37,'Sweep coverage')
    print('PASS Phase 1 sweep',frame.cid.nunique(),'conditions')
    return set(names)

def later(d,out,seqs,first):
    from p2exec import p2_execute as E
    from scripts import reanalyze
    V,code=screening_code()
    from pulsedb_afe.tools.check_subject_overlap import person_id, read_subject_field
    blocked=first.union(map(person_id,read_subject_field(d.work/'VitalDB_Train_Subset.mat')))
    require(not blocked.intersection(seqs[0][:796]+seqs[1][:538]),'Cohort overlap')
    stats=[]
    cohorts={}
    for stage,seq,cap,target in zip(('p2','3b'),seqs,(796,538),(458,290)):
        states=[]
        selected=[]
        for sid in seq[:cap]:
            require(len(selected)<target,'Reached target early')
            p=d.later/(sid+'.mat')
            require(p.is_file() and not p.is_symlink() and p.stat().st_nlink==1,'Use regular independent files')
            r=V.screen_file(str(p),code,52)
            require(r['status'] in (V.ELIGIBLE,V.INELIGIBLE_FEW,V.INELIGIBLE_SINGLE,code.p2_rules.EXCLUDE_MULTIPLE_CASES),'Unresolved screening')
            states.append(r['status'])
            if r['status']==V.ELIGIBLE:
                selected.append((sid,p,r['n_eligible_windows'],r['file_sha256']))
        stats.append(counts(stage,states,seq))
        cohorts[stage]=selected
        print('Screened',stage,stats[-1],flush=True)
    (out/'flow.json').write_text(json.dumps(stats, indent=2))
    render_flow(out/'figures',stats)
    pred,_=E.load_predictors(code,design('p2',code),str(d.models),'cpu')
    stages=[('p2','p2_execution'),('3b','p3_analysis'),('3ar','p3ar_analysis')]
    if d.include_3a:
        stages.append(('3a','p3a_analysis'))
    for stage,dest in stages:
        ex=design(stage,code)
        folder=out/('private-'+stage)
        folder.mkdir()
        with (folder/'predictions.csv').open('x',newline='') as fp:
            writer=csv.writer(fp)
            writer.writerow(ex.sweep.COLS)
            for i,(sid,p,n,h) in enumerate(cohorts['p2' if stage in ('3a','3ar') else stage],1):
                require(digest(p)==h,'Recording changed')
                rows=subject(stage,V,code,ex,pred,p,sid,n)
                require(len(rows)=={'p2':3380,'3b':884,'3a':7436,'3ar':7436}[stage],'Incomplete predictions')
                writer.writerows(rows)
                if i%10==0:
                    print(stage,i,'processed',flush=True)
        reanalyze.run(stage,folder,out/dest)
        plot_stage(stage,out,out/'figures')
    return stats


def plot_stage(stage, root, dest):
    from scripts import figures as f
    if stage == "phase1":
        df = f.table(root/"sweep/summary_macro.csv", 144, ["target", "mode", "cid"])
        f.panels(df, dest, False)
    elif stage == "p2":
        df = f.table(root/"p2_execution/hypotheses.csv", 458, ["target", "param"])
        f.forest(df, dest, "fig2")
    elif stage == "3b":
        df = f.table(root/"p3_analysis/hypotheses.csv", 290, ["id"])
        for name in ("fig3", "figS1"):
            f.forest(df, dest, name)
    elif stage == "3ar":
        df = f.table(root/"p3ar_analysis/ladder.csv", 458, ["target", "mode", "step"])
        f.panels(df, dest, True)


def redraw(first, later_root, dest):
    stats = json.loads((later_root/"flow.json").read_text())
    require(len(stats) == 2, "Expected two cohorts")
    for row, total, assessed, selected in zip(stats, (880,580), (796,538), (458,290)):
        require(set(row) == {"assessed","eligible","pool","few","single","multiple"}
                and all(type(v) is int and v >= 0 for v in row.values())
                and (row["pool"], row["assessed"], row["eligible"]) == (total, assessed, selected)
                and sum(row[k] for k in ("eligible","few","single","multiple")) == assessed,
                "Invalid screening flow")
    render_flow(dest, stats)
    plot_stage("phase1", first, dest)
    for stage in ("p2", "3b", "3ar"):
        plot_stage(stage, later_root, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["synthetic", "smoke", "phase1", "later", "all", "redraw"])
    parser.add_argument("--data", type=Path, help="Local subset MAT directory")
    parser.add_argument("--models", type=Path, help="Frozen checkpoints directory")
    parser.add_argument("--first", type=Path, help="Individual Phase 1 MAT directory")
    parser.add_argument("--later", type=Path, help="Individual candidate MAT directory")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pilots", type=Path, help="Original five exclusions with 1385 candidate names")
    group.add_argument("--pool", type=Path, help="Local post-exclusion pool of 1380 IDs")
    parser.add_argument("--include-3a", action="store_true", help="Also run the original fixed-window comparison")
    parser.add_argument("--phase1-results", type=Path, help="Phase 1 output root for redraw")
    parser.add_argument("--later-results", type=Path, help="Later output root for redraw")
    parser.add_argument("--out", type=Path, help="Fresh private output outside checkout")
    args = parser.parse_args()
    require(Path.cwd().resolve() == ROOT, "Run from the checkout root")
    os.umask(0o077)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.mode == "synthetic":
        return synthetic()
    if args.out is None:
        parser.error("--out is required")
    out = args.out.resolve()
    require(not out.is_relative_to(ROOT) and not out.exists(), "Use a fresh output outside Git")
    if args.mode == "redraw":
        if not (args.phase1_results and args.later_results):
            parser.error("Supply --phase1-results and --later-results")
        out.mkdir(parents=True)
        return redraw(args.phase1_results, args.later_results, out)
    if not args.data:
        parser.error("--data is required")
    root = args.data.resolve()
    d = NS(work=root, models=args.models or root/"pulsedb_outputs",
           first=args.first or root/"PulseDB_Vital_selected",
           later=args.later or root/"PulseDB_Vital_phase2_candidates_1385",
           include_3a=args.include_3a)
    if args.mode in ("later", "all"):
        from scripts.checkpoints import verify
        verify(d.models)
        seqs = orders(d.later, args.pilots, args.pool)
    out.mkdir(parents=True)
    if args.mode != "later":
        first = phase1(d, out, args.mode == "smoke")
        if args.mode == "smoke":
            return
        plot_stage("phase1", out, out/"figures")
    else:
        from pulsedb_afe.tools.check_subject_overlap import person_id, read_subject_field
        first = {person_id(s) for s in read_subject_field(root/"VitalDB_CalFree_Test_Subset.mat")}
        require(len(first) == 144, "Unexpected CalFree cohort")
    if args.mode in ("later", "all"):
        later(d, out, seqs, first)


if __name__ == "__main__":
    main()
