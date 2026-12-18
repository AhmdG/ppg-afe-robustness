#!/usr/bin/env python3
"""Check frozen BP prediction identity after raw-to-model PPG reconstruction.

Dependencies: numpy pandas scipy h5py torch and
PulseDB_v2_raw_to_model_validation.py (in the same directory).

This is a model-level bridge check, NOT an AFE sensitivity sweep. It
compares stored PPG_F vs raw->Cheby2->minmax for verified eligible segments
and checks saved training-time predictions against the stored PPG_F model run.

Example:
  python PulseDB_v2_model_identity.py \\
    --segments-dir PulseDB_Vital_selected \\
    --manifest-csv PulseDB_v2_context_audit/context_eligibility_manifest.csv \\
    --verification-csv PulseDB_v2_context_audit/context_reconstruction_check.csv \\
    --outputs pulsedb_outputs \\
    --out-dir PulseDB_model_identity

Optional: --max-per-subject 12 (default, quick stratified diagnostic),
          --all-verified (all 43,733 eligible rows; GPU recommended),
          --max-subjects 2 (quick smoke test), --device cuda|cpu|auto.
"""
from __future__ import annotations
import argparse
import io
import json
import zipfile
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import cheby2, sosfiltfilt
import torch

from PulseDB_v2_raw_to_model_validation import SubjectMat, add_context, minmax

from torch import nn, Tensor

def conv3x1(in_channels, out_channels, stride=1) -> nn.Conv1d:
    return nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride,
                     padding=1, groups=1, bias=False, dilation=1)

def conv1x1(in_channels, out_channels, stride=1) -> nn.Conv1d:
    return nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    expansion: int = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None, norm_layer=nn.BatchNorm1d):
        super().__init__()
        self.conv1 = conv3x1(in_channels, out_channels, stride=stride)
        self.bn1 = norm_layer(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x1(out_channels, out_channels, stride=1)
        self.bn2 = norm_layer(out_channels)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)


class PulseDBResNet1D(nn.Module):
    """PulseDB ResNet18_1D topology; conv1 input channels = 1 (PPG only)."""

    def __init__(self, in_channels=1, layers=(2, 2, 2, 2), num_outputs=1,
                 zero_init_residual=False, norm_layer=nn.BatchNorm1d):
        super().__init__()
        self._norm_layer = norm_layer
        self.input_channels = 64

        self.conv1 = nn.Conv1d(in_channels, self.input_channels, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = norm_layer(self.input_channels)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(BasicBlock, 64, layers[0])
        self.layer2 = self._make_layer(BasicBlock, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(BasicBlock, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(BasicBlock, 512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(512 * BasicBlock.expansion, num_outputs)

        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block, out_channels, num_blocks, stride=1) -> nn.Sequential:
        norm_layer = self._norm_layer
        downsample = None
        if stride != 1 or self.input_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.input_channels, out_channels * block.expansion, stride),
                norm_layer(out_channels * block.expansion),
            )
        layers = [block(self.input_channels, out_channels, stride, downsample, norm_layer)]
        self.input_channels = out_channels * block.expansion
        for _ in range(1, num_blocks):
            layers.append(block(self.input_channels, out_channels, norm_layer=norm_layer))
        return nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = torch.flatten(self.avgpool(x), 1)
        return self.fc(x)


class DirectoryOutputs:
    """Expose the small set of archive methods used by this script for folders."""

    def __init__(self, directory: Path):
        self.directory = directory
        self._cache = {}

    def _resolve(self, filename: str) -> Path:
        if filename not in self._cache:
            direct = self.directory / filename
            if direct.is_file():
                match = direct
            else:
                matches = list(self.directory.rglob(filename))
                if not matches:
                    raise FileNotFoundError(
                        f"Missing {filename!r} inside outputs folder {self.directory}. "
                        "This folder needs e0_predictions.csv plus both .pt checkpoints."
                    )
                if len(matches) != 1:
                    raise ValueError(
                        f"Multiple matches for {filename!r} in {self.directory}: {matches}. "
                        "Please provide a folder containing a unique file of each name."
                    )
                match = matches[0]
            self._cache[filename] = match
        return self._cache[filename]

    def namelist(self):
        return [p.name for p in self.directory.rglob('*') if p.is_file()]

    def read(self, filename):
        return self._resolve(filename).read_bytes()


@contextmanager
def open_outputs(path: Path):
    if path.is_dir():
        source = DirectoryOutputs(path)
        for required_file in ('e0_predictions.csv',
                              'pulsedb_ppgonly_resnet18_sbp.pt',
                              'pulsedb_ppgonly_resnet18_dbp.pt'):
            source._resolve(required_file)
        yield source
    elif path.is_file() and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            yield archive
    else:
        raise ValueError(f"--outputs must point to a folder or ZIP archive, got: {path}")


def load_model(archive, target, device):
    fname = f'pulsedb_ppgonly_resnet18_{target.lower()}.pt'
    if fname not in archive.namelist():
        raise FileNotFoundError(f'{fname} not found in --outputs')
    # weights_only=True prevents arbitrary object loading; use only your own checkpoints.
    ck = torch.load(io.BytesIO(archive.read(fname)), map_location='cpu', weights_only=True)
    if ck.get('input_channels') != 1 or 'state_dict' not in ck:
        raise ValueError(f'Unexpected checkpoint structure for {target}')
    model = PulseDBResNet1D(in_channels=1, num_outputs=1)
    model.load_state_dict(ck['state_dict'], strict=True)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.inference_mode()
def predict(model, waves, batch_size, device):
    if not waves:
        return np.zeros(0, dtype=np.float64)
    arr = np.asarray(waves, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 1250:
        raise ValueError(f'Expected (N,1250) PPG, got {arr.shape}')
    outputs = []
    for k in range(0, len(arr), batch_size):
        x = torch.from_numpy(np.ascontiguousarray(arr[k:k+batch_size, None, :])).to(device)
        outputs.append(model(x).reshape(-1).cpu().numpy())
    return np.concatenate(outputs).astype(np.float64)


def dist_summary(x):
    arr = np.asarray(x, dtype=float)
    if not len(arr): return None
    return dict(n=int(len(arr)), mean=float(arr.mean()), median=float(np.median(arr)),
                p90=float(np.quantile(arr,.9)), p99=float(np.quantile(arr,.99)),
                max=float(np.max(arr)))


def choose_records(a, cap):
    # Evenly spaced in native segment-index ordering, not randomized subset rows.
    a = a.sort_values('segment_index_python_0based')
    if cap == 0 or len(a) <= cap:
        return a
    choices = np.unique(np.linspace(0, len(a)-1, cap, dtype=int))
    return a.iloc[choices]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--segments-dir', type=Path, required=True)
    parser.add_argument('--manifest-csv', type=Path, required=True)
    parser.add_argument('--verification-csv', type=Path, required=True)
    parser.add_argument('--outputs', '--outputs-zip', dest='outputs', type=Path, required=True,
                        help='Path to pulsedb_outputs folder OR original pulsedb_outputs.zip')
    parser.add_argument('--out-dir', type=Path, default=Path('PulseDB_model_identity'))
    parser.add_argument('--max-per-subject', type=int, default=12, help='Per-subject selected verified segments, default 12')
    parser.add_argument('--all-verified', action='store_true', help='Use every verified segment, overrides --max-per-subject; GPU advised')
    parser.add_argument('--max-subjects', type=int, default=0, help='Process only first N subject files for a smoke test')
    parser.add_argument('--device', choices=('auto','cpu','cuda'), default='auto')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--num-cpu-threads', type=int, default=4)
    parser.add_argument('--fs', type=float, default=125.0)
    parser.add_argument('--context-segments', type=int, default=4)
    parser.add_argument('--wave-rmse-threshold', type=float, default=0.001)
    args = parser.parse_args()
    for p in (args.segments_dir,args.manifest_csv,args.verification_csv,args.outputs):
        if not p.exists(): parser.error(f'Missing input: {p}')
    if args.max_per_subject < 1 or args.batch_size < 1 or args.context_segments < 1 or args.num_cpu_threads < 1:
        parser.error('Invalid sampling or batch parameters')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('--device cuda requested but CUDA unavailable')
    device = torch.device('cuda' if (args.device=='cuda' or (args.device=='auto' and torch.cuda.is_available())) else 'cpu')
    if device.type == 'cpu':
        torch.set_num_threads(args.num_cpu_threads)
    print('Using device:',device,flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(args.manifest_csv)
    v = pd.read_csv(args.verification_csv)
    required = {'subset_row_0based','subject_filename','Subj_Name','segment_index_python_0based','has_both_context'}
    if not required.issubset(manifest.columns):
        parser.error(f'Manifest missing columns {required-set(manifest.columns)}')
    if not {'subset_row_0based','pass','raw_filter_normalize_rmse'}.issubset(v.columns):
        parser.error('Verification CSV missing columns subset_row_0based, pass, raw_filter_normalize_rmse')
    if v.subset_row_0based.duplicated().any() or manifest.subset_row_0based.duplicated().any():
        parser.error('Duplicate subset_row_0based in input files')
    eligible = manifest[manifest.has_both_context.eq(1)].merge(
        v[['subset_row_0based','pass','raw_filter_normalize_rmse']],
        on='subset_row_0based', how='inner',validate='one_to_one')
    eligible = eligible[eligible['pass'].eq(1) & eligible.raw_filter_normalize_rmse.le(args.wave_rmse_threshold)]
    if not len(eligible): parser.error('No verified eligible rows')
    files = sorted(eligible.subject_filename.unique())
    if args.max_subjects: files=files[:args.max_subjects]

    if not args.all_verified:
        rows = [choose_records(eligible[eligible.subject_filename.eq(f)],args.max_per_subject) for f in files]
        chosen = pd.concat(rows, ignore_index=True)
    else:
        chosen=eligible[eligible.subject_filename.isin(files)]
    print(f'Verified eligible total: {len(eligible)}; testing {len(chosen)} records in {len(files)} files',flush=True)
    sos = cheby2(4,20,[0.5,8],btype='bandpass',fs=args.fs,output='sos')

    with open_outputs(args.outputs) as archive:
        e0 = pd.read_csv(io.BytesIO(archive.read('e0_predictions.csv')))
        if not {'record_index','subject','SBP_pred','DBP_pred','SBP_true','DBP_true'}.issubset(e0.columns):
            raise ValueError('Unexpected e0_predictions.csv schema')
        if e0.record_index.duplicated().any(): raise ValueError('Duplicate e0 record_index')
        e0 = e0.set_index('record_index')
        models={t:load_model(archive,t,device) for t in ('SBP','DBP')}

    output=[]; problems=[]; subject_rows=[]
    for k,fname in enumerate(files, 1):
        recs=chosen[chosen.subject_filename.eq(fname)].sort_values('subset_row_0based')
        stored=[]; recon=[]; metas=[]
        try:
            with SubjectMat(args.segments_dir/fname, max_cache=256) as mat:
                for r in recs.itertuples(index=False):
                    idx=int(r.segment_index_python_0based)
                    row=int(r.subset_row_0based)
                    try:
                        if row not in e0.index or str(e0.loc[row,'subject']) != str(r.Subj_Name):
                            raise ValueError('Saved prediction/subset subject mismatch')
                        raw=mat.get(idx,'PPG_Record'); t=mat.get(idx,'T')
                        gt=mat.get(idx,'PPG_F'); ff=mat.get(idx,'PPG_Record_F')
                        ctx,sl,nl,nr=add_context(mat,idx,raw,t,args.fs,args.context_segments)
                        if not (nl>=1 and nr>=1): raise ValueError('Context no longer valid')
                        approx=minmax(sosfiltfilt(sos,ctx)[sl]); fromfiltered=minmax(ff)
                        if approx is None or fromfiltered is None or len(gt)!=1250 or len(approx)!=1250:
                            raise ValueError('Invalid window length or normalization')
                        rmse=float(np.sqrt(np.mean((approx-gt)**2)))
                        if rmse>args.wave_rmse_threshold:
                            raise ValueError(f'Waveform RMSE {rmse:.6g} above threshold')
                        # Waveforms are not written to output, only summary measurements.
                        stored.append(np.asarray(gt,dtype=np.float32))
                        recon.append(np.asarray(approx,dtype=np.float32))
                        metas.append({'record_index':row,'subject':str(r.Subj_Name),
                                      'filename':fname,'segment_index':idx,
                                      'wave_rmse':rmse,
                                      'stored_minmax_rmse':float(np.sqrt(np.mean((fromfiltered-gt)**2))),
                                      'SBP_true':float(e0.loc[row,'SBP_true']),
                                      'DBP_true':float(e0.loc[row,'DBP_true']),
                                      'SBP_saved':float(e0.loc[row,'SBP_pred']),
                                      'DBP_saved':float(e0.loc[row,'DBP_pred'])})
                    except Exception as exc:
                        problems.append({'filename':fname,'record_index':row,'error':str(exc)})
        except Exception as exc:
            problems.append({'filename':fname,'stage':'read','error':str(exc)})
        if not stored:
            print(f'[{k}/{len(files)}] {fname}: no valid rows',flush=True)
            continue
        for t in ('SBP','DBP'):
            p0=predict(models[t],stored,args.batch_size,device)
            p1=predict(models[t],recon,args.batch_size,device)
            for i,m in enumerate(metas):
                m[f'{t}_stored_prediction']=float(p0[i])
                m[f'{t}_reconstructed_prediction']=float(p1[i])
                m[f'{t}_checkpoint_minus_saved']=float(p0[i]-m[f'{t}_saved'])
                m[f'{t}_reconstructed_minus_stored']=float(p1[i]-p0[i])
        output.extend(metas)
        substat={'subject_filename':fname,'segments':len(metas)}
        for t in ('SBP','DBP'):
            substat[f'{t}_abs_prediction_difference_mean']=float(np.mean([abs(m[f'{t}_reconstructed_minus_stored']) for m in metas]))
            substat[f'{t}_abs_checkpoint_error_max']=float(max(abs(m[f'{t}_checkpoint_minus_saved']) for m in metas))
        subject_rows.append(substat)
        print(f'[{k}/{len(files)}] {fname}: {len(metas)} segments processed',flush=True)

    if not output: raise RuntimeError('No segments processed; inspect inputs and errors')
    out=pd.DataFrame(output).sort_values('record_index')
    out.to_csv(args.out_dir/'model_identity_segments.csv',index=False)
    pd.DataFrame(subject_rows).to_csv(args.out_dir/'model_identity_subjects.csv',index=False)
    result={'study':'Frozen ResNet18 raw-to-model identity (no AFE perturbation)',
            'subjects_tested':int(out.subject.nunique()),'segments_tested':len(out),
            'sampling_note':'all eligible' if args.all_verified else f'up to {args.max_per_subject} per subject, spread in segment-index order',
            'input_wave_rmse':dist_summary(out.wave_rmse.to_numpy()),
            'input_stored_minmax_rmse':dist_summary(out.stored_minmax_rmse.to_numpy()),
            'device':str(device),'problems_count':len(problems),'problems_first_30':problems[:30],
            'checkpoint_predictions_compared_with_original_e0':True,
            'requires_further_work':['No AFE perturbation has been tested here.',
                                      'Raw amplitude units remain uncalibrated; no electrical AFE spec is inferred.',
                                      'A high correlation in BP predictions does not by itself establish identity; check absolute differences and tails.']}
    for t in ('SBP','DBP'):
        diff0=np.abs(out[f'{t}_checkpoint_minus_saved'].to_numpy())
        diff1=np.abs(out[f'{t}_reconstructed_minus_stored'].to_numpy())
        truth=out[f'{t}_true'].to_numpy()
        result[t]={'checkpoint_vs_saved_abs_mmHg':dist_summary(diff0),
                   'reconstruction_vs_stored_abs_mmHg':dist_summary(diff1),
                   'baseline_mae_stored':float(np.mean(np.abs(out[f'{t}_stored_prediction'].to_numpy()-truth))),
                   'baseline_mae_reconstructed':float(np.mean(np.abs(out[f'{t}_reconstructed_prediction'].to_numpy()-truth))),
                   'baseline_mae_delta_mmHg':float(np.mean(np.abs(out[f'{t}_reconstructed_prediction'].to_numpy()-truth))-np.mean(np.abs(out[f'{t}_stored_prediction'].to_numpy()-truth))),
                   'checkpoint_repro_within_0p1mmHg':bool(np.max(diff0)<0.1),
                   'reconstruction_diff_within_0p1mmHg_fraction':float(np.mean(diff1<=0.1)),
                   'reconstruction_diff_within_0p5mmHg_fraction':float(np.mean(diff1<=0.5))}
    with open(args.out_dir/'model_identity_summary.json','w') as f:
        json.dump(result,f,indent=2)
    for t in ('SBP','DBP'):
        print(f'{t}: checkpoint vs saved max {result[t]["checkpoint_vs_saved_abs_mmHg"]["max"]:.6f} mmHg; '
              f'raw reconstruct vs stored median {result[t]["reconstruction_vs_stored_abs_mmHg"]["median"]:.6f} '
              f'p99 {result[t]["reconstruction_vs_stored_abs_mmHg"]["p99"]:.6f} '
              f'max {result[t]["reconstruction_vs_stored_abs_mmHg"]["max"]:.6f} mmHg',flush=True)
    print(f'Completed {len(out)} rows; problems={len(problems)}; output={args.out_dir.resolve()}',flush=True)
    return 0 if len(problems)==0 and all(result[t]['checkpoint_repro_within_0p1mmHg'] for t in ('SBP','DBP')) else 2

if __name__=='__main__':
    raise SystemExit(main())
