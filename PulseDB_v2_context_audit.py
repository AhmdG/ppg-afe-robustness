#!/usr/bin/env python3
"""Audit v2 PulseDB context availability and candidate preprocessing match.

Reads the existing selected_segments.csv and the local PulseDB_Vital subject .mat
files. Does NOT require the BP models. Does NOT export waveforms. This file
requires PulseDB_v2_raw_to_model_validation.py in the same directory.

A *candidate* segment has continuous source-window neighbors on both sides, so
an offline zero-phase filter can be evaluated without missing raw context.
That is not itself proof of the AFE hypothesis; an optional numerical check
compares raw->Cheby2->minmax against stored PPG_F on sample/all candidates.

Example:
  python PulseDB_v2_context_audit.py --segments-dir PulseDB_Vital_selected \\
    --selection-csv selected_segments.csv --out-dir PulseDB_v2_context_audit

Optional exhaustive baseline identity validation:
  ... --verify-all
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from collections import OrderedDict
import numpy as np
from scipy.signal import cheby2, sosfiltfilt

from PulseDB_v2_raw_to_model_validation import (
    SubjectMat, selection_by_file, minmax, add_context
)


def write_csv(path, rows):
    if not rows:
        return
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class TimeEdges:
    """Read just first/last sample of T when MATLAB HDF5 supplies references."""
    def __init__(self, mat, max_cache=4096):
        self.mat=mat
        self.cache=OrderedDict()
        self.max_cache=max_cache
    def get(self, index):
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        mat=self.mat
        if index < 0 or index >= mat.n:
            return None
        if mat.h5:
            ds=mat.data['T']
            pos=np.unravel_index(index, ds.shape, order='F')
            ref=ds[pos]
            if not ref:
                return None
            z=mat.file[ref]
            if not z.shape or not np.prod(z.shape):
                return None
            first=float(z[tuple(0 for _ in z.shape)])
            last=float(z[tuple(dim-1 for dim in z.shape)])
            val=(first,last,int(np.prod(z.shape)))
        else:
            t=mat.get(index,'T')
            val=(float(t[0]),float(t[-1]),len(t)) if len(t) else None
        if val is None or not np.isfinite(val[:2]).all():
            return None
        self.cache[index]=val
        if len(self.cache)>self.max_cache:
            self.cache.popitem(last=False)
        return val
    def neighbors(self, idx, fs, max_side):
        center=self.get(idx)
        if center is None or center[2] < 200:
            return 0,0
        dt=1/fs; tol=0.05*dt
        nL=0; current=center
        for k in range(idx-1,max(-1,idx-max_side-1),-1):
            prev=self.get(k)
            if prev is None or prev[2]!=center[2] or abs((current[0]-prev[1])-dt)>tol:
                break
            nL+=1; current=prev
        nR=0; current=center
        for k in range(idx+1,min(self.mat.n,idx+max_side+1)):
            nxt=self.get(k)
            if nxt is None or nxt[2]!=center[2] or abs((nxt[0]-current[1])-dt)>tol:
                break
            nR+=1; current=nxt
        return nL,nR


def serialize_np(v):
    if isinstance(v,(np.floating,)):
        return float(v)
    if isinstance(v,(np.integer,)):
        return int(v)
    raise TypeError(type(v))


def main():
    p=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--segments-dir',required=True,type=Path)
    p.add_argument('--selection-csv',required=True,type=Path)
    p.add_argument('--out-dir',type=Path,default=Path('PulseDB_v2_context_audit'))
    p.add_argument('--fs',type=float,default=125.0)
    p.add_argument('--context-segments',type=int,default=4,help='Test up to this many source neighbors on each side')
    p.add_argument('--min-context-each-side',type=int,default=1,help='Neighbor criterion for candidate windows')
    p.add_argument('--verify-per-subject',type=int,default=3,help='Verify this many candidates per subject')
    p.add_argument('--verify-all',action='store_true',help='Filter and compare EVERY candidate; can take longer')
    p.add_argument('--max-subjects',type=int,default=0,help='For local smoke tests')
    p.add_argument('--rmse-threshold',type=float,default=1e-3)
    args=p.parse_args()
    if not args.segments_dir.is_dir() or not args.selection_csv.is_file():
        p.error('Missing --segments-dir or --selection-csv')
    if args.context_segments<1 or args.min_context_each_side<1 or args.context_segments<args.min_context_each_side:
        p.error('Require 1 <= --min-context-each-side <= --context-segments')
    if args.verify_per_subject<0 or args.fs<=16 or args.rmse_threshold<=0:
        p.error('Invalid verification parameters')
    args.out_dir.mkdir(parents=True,exist_ok=True)
    selections=selection_by_file(args.selection_csv)
    filenames=sorted(selections)
    if args.max_subjects:
        filenames=filenames[:args.max_subjects]

    sos=cheby2(4,20,[0.5,8],btype='bandpass',fs=args.fs,output='sos')
    manifest=[]; subject_summary=[]; verification=[]; problems=[]
    for ifile,fname in enumerate(filenames,1):
        try:
            with SubjectMat(args.segments_dir/fname,max_cache=256) as mat:
                if not {'T','PPG_Record','PPG_Record_F','PPG_F'}.issubset(mat.fields):
                    raise KeyError('Missing required fields')
                edges=TimeEdges(mat)
                rows=[]
                for idx,subject,subset_row in sorted(selections[fname],key=lambda z:z[0]):
                    nl,nr=edges.neighbors(idx,args.fs,args.context_segments)
                    candidate=(nl>=args.min_context_each_side and nr>=args.min_context_each_side)
                    rec={'subset_row_0based':int(subset_row),'Subj_Name':subject,'subject_filename':fname,
                         'segment_index_python_0based':int(idx),'context_left':int(nl),'context_right':int(nr),
                         'has_both_context':int(candidate)}
                    rows.append(rec)
                manifest.extend(rows)
                eligible=[r for r in rows if r['has_both_context']]
                chosen=eligible if args.verify_all else ([eligible[int(i)] for i in np.unique(np.linspace(0,len(eligible)-1,num=min(args.verify_per_subject,len(eligible)),dtype=int))] if eligible and args.verify_per_subject else [])
                vcount=0
                for rec in chosen:
                    idx=rec['segment_index_python_0based']
                    try:
                        raw=mat.get(idx,'PPG_Record'); t=mat.get(idx,'T')
                        stored_filtered=mat.get(idx,'PPG_Record_F'); truth=mat.get(idx,'PPG_F')
                        context,cent,cl,cr=add_context(mat,idx,raw,t,args.fs,args.context_segments)
                        yy=sosfiltfilt(sos,context)[cent]
                        pred=minmax(yy)
                        exact=minmax(stored_filtered)
                        if pred is None or exact is None or len(pred)!=len(truth):
                            raise ValueError('Degenerate normalized waveform')
                        rmse=float(np.sqrt(np.mean((pred-truth)**2)))
                        norm_rmse=float(np.sqrt(np.mean((exact-truth)**2)))
                        verification.append({'subject_filename':fname,'Subj_Name':rec['Subj_Name'],
                            'subset_row_0based':rec['subset_row_0based'],'segment_index_python_0based':idx,
                            'context_left':cl,'context_right':cr,'raw_filter_normalize_rmse':rmse,
                            'stored_filter_normalize_rmse':norm_rmse,'pass':int(rmse<=args.rmse_threshold)})
                        vcount+=1
                    except Exception as e:
                        problems.append({'filename':fname,'segment_index':idx,'stage':'verify','error':str(e)})
                subject_summary.append({'subject_filename':fname,'Subj_Name':rows[0]['Subj_Name'] if rows else '',
                    'selected_segments':len(rows),'candidate_segments':len(eligible),
                    'candidate_fraction':len(eligible)/len(rows) if rows else 0,
                    'verified_segments':vcount})
                print(f'[{ifile}/{len(filenames)}] {fname}: selected={len(rows)}, '
                    f'candidate={len(eligible)}, checked={vcount}',flush=True)
        except Exception as e:
            problems.append({'filename':fname,'stage':'file','error':type(e).__name__+': '+str(e)})
            print(f'[{ifile}/{len(filenames)}] ERROR {fname}: {e}',flush=True)
    manifest.sort(key=lambda r:r['subset_row_0based'])
    write_csv(args.out_dir/'context_eligibility_manifest.csv',manifest)
    write_csv(args.out_dir/'subject_context_coverage.csv',subject_summary)
    write_csv(args.out_dir/'context_reconstruction_check.csv',verification)
    rv=np.asarray([r['raw_filter_normalize_rmse'] for r in verification],dtype=float)
    summary={'study':'PulseDB v2 context eligibility / baseline raw-to-model identity',
        'subjects_processed':len(subject_summary),'selected_segments':len(manifest),
        'segments_with_both_context':sum(r['has_both_context'] for r in manifest),
        'fraction_with_both_context':float(np.mean([r['has_both_context'] for r in manifest])) if manifest else 0,
        'subjects_with_any_eligible':sum(r['candidate_segments']>0 for r in subject_summary),
        'verification_mode':'all eligible segments' if args.verify_all else f'up to {args.verify_per_subject} per subject',
        'verification_n':len(verification),'verification_pass_tolerance':args.rmse_threshold,
        'verification_pass_n':sum(r['pass'] for r in verification),
        'verification_rmse_median':float(np.median(rv)) if len(rv) else None,
        'verification_rmse_p90':float(np.quantile(rv,.9)) if len(rv) else None,
        'verification_rmse_max':float(rv.max()) if len(rv) else None,
        'method':'Chebyshev-II order 4, rs 20 dB, Wn=[0.5,8] Hz, sosfiltfilt; minmax per 10-s segment',
        'sampling_hz':args.fs,'context_limit_each_side':args.context_segments,
        'min_context_each_side':args.min_context_each_side,
        'problems_count':len(problems),'problems_first_30':problems[:30],
        'caveats':['A candidate window is not guaranteed a numerically verified window unless --verify-all was used.',
            'Time-adjacent PPG source windows may still be correlated physiologically.',
            'Raw recorded units are not calibrated electrical input units.',
            'Chebyshev-II digital preprocessing is not a physical analog AFE.']}
    with open(args.out_dir/'context_audit_summary.json','w') as f:
        json.dump(summary,f,indent=2,default=serialize_np)
    print('\n=== V3 CONTEXT AUDIT ===')
    print(f"Selected {summary['selected_segments']}, candidate {summary['segments_with_both_context']} "
        f"({summary['fraction_with_both_context']:.1%}); subjects with candidate {summary['subjects_with_any_eligible']}")
    print(f"Numerical check: {summary['verification_pass_n']}/{summary['verification_n']} pass "
        f"RMSE <= {args.rmse_threshold}; errors={len(problems)}")
    print('Output:',args.out_dir.resolve())
    return 0 if manifest and not any(x.get('stage')=='file' for x in problems) else 2

if __name__=='__main__':
    raise SystemExit(main())
