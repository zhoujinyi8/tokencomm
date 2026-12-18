"""Paired no-class experiment on the exact 300 stage80 coordinates.
Run --prepare once, then --shard 0, --shard 1, --shard 2 in separate processes.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np
import run_stage79_multiseed as first
from run_stage79_multiseed import RUN, OFFICIAL, PHY, OLD, MODEL, sha, read, save, check

BASE=RUN/'stage80_plan.json'
BASE_SHA='d496eb3217e7290e0e37c067440b972a8ca7987d06551bac96a48b6dfa334c2d'
PLAN=RUN/'stage81_plan.json'
AUDIT=RUN/'stage80_token_audit.json'
OUT=RUN/'stage81_cases'


def prepare():
    check(not PLAN.exists() and not OUT.exists() and sha(BASE)==BASE_SHA,'parent or existing plan')
    base=read(BASE)
    audit=read(AUDIT)
    check(audit['all_checks_passed'] and audit['plan_sha256']==BASE_SHA,'parent audit')
    check(len(audit['case_sha256'])==len(base['cases'])==300,'parent coverage')
    check(sha(RUN/'stage80_public_rows.json')==read(RUN/'stage80_paired_summary.json')['public_rows_sha256'],'published data')
    for k,h in base['source_sha256'].items():
        check(sha(RUN/k)==h,k)
    for j,c in enumerate(base['cases']):
        check(sha(PHY/(c['stem']+'.npz'))==c['phy_sha256'],c['stem'])
        check(sha(OLD/(c['stem']+'.npz'))==c['reference_ids_sha256'],c['key'])
        check(c['seed']==base['seeds'][(j//2)%3],c['key'])
        check(sha(RUN/'stage80_cases'/(c['key']+'.json'))==audit['case_sha256'][c['key']],c['key'])
    plan=dict(base,stage=81,created_utc=datetime.now(timezone.utc).isoformat(),path='receiver_crc_without_cmi',
              class_mode=0,dummy_label=0,stage80_plan_sha256=BASE_SHA,stage80_audit_sha256=sha(AUDIT),
              stage80_public_sha256=sha(RUN/'stage80_public_rows.json'),runner_sha256=sha(Path(__file__)),
              new_generations=300,reused_from_stage79=0,probe_count=2,
              protocol='Exact stage80 grid, CRC mask, masked input, CPU generator and seeds. w=0 and dummy label 0, no true class is loaded into the generator. Require drop_label on every transformer call. For image 0, trial 1 and seed 20261124 at both SNRs repeat with placeholder 999 and require identical IDs. Exclude the two extra probes from the panel.',
              analysis='Primary effect is class supplied (stage80) minus class absent (stage81). Also compare each to direct decoding. Equal mean over seeds and trials, then ten images. Paired image percentile bootstrap, 20000 draws with seed 7906. Report both SNRs and change of effect from 6 to 8 dB.',
              limits='Ten development images, existing PHY inputs, no holdout or fitting. Supplied-class airtime not counted. Use actual residual token error across 256 positions.')
    OUT.mkdir()
    save(PLAN,plan)
    print('Prepared',len(plan['cases']),sha(PLAN))


class Generator:
    """Observe all transformer condition flags without modifying the author code."""
    def __init__(self,plan):
        for k,v in plan['author_source_sha256'].items():
            check(sha(OFFICIAL/k)==v,k)
        check(sha(MODEL)==plan['weights']['pretrained/official_tokcom/MaskGIT_ImageNet_256.pth'],'weight')
        import torch
        torch.set_num_threads(plan['threads'])
        sys.path.insert(0,str(OFFICIAL))
        from Network.transformer import MaskTransformer
        from Trainer.vit import MaskGIT
        net=MaskTransformer(img_size=256,hidden_dim=768,codebook_size=1024,depth=24,heads=16,mlp_dim=3072,dropout=.1).eval()
        net.load_state_dict(torch.load(MODEL,map_location='cpu',weights_only=True,mmap=True)['model_state_dict'],strict=True,assign=True)
        def observe(module,args,kwargs):
            drop=kwargs['drop_label']
            check(drop.dtype==torch.bool and drop.numel()==1 and bool(drop.item())==(self.mode==0),'class state')
            check(args[1].item()==self.label,'input label')
            self.calls+=1
        net.register_forward_pre_hook(observe,with_kwargs=True)
        self.traces=[]
        def record(ids):
            self.traces.append(ids.detach().clone())
            return self.traces[-1]
        h=SimpleNamespace(vit=net,ae=SimpleNamespace(decode_code=record),patch_size=16,codebook_size=1024,args=SimpleNamespace(device='cpu'))
        h.adap_sche=lambda step,mode:MaskGIT.adap_sche(h,step,mode=mode)
        self.harness,self.model,self.torch,self.params=h,MaskGIT,torch,plan['generation_parameters']

    def generate(self,rx,tx,mask,seed,label,mode):
        torch=self.torch
        self.calls,self.label,self.mode=0,label,mode
        self.traces.clear()
        with torch.inference_mode():
            torch.manual_seed(seed)
            np.random.seed(seed)
            x=rx.clone()
            x[mask]=1024
            check(mask.any(),'empty input mask')
            g=self.model.GenDecoding(self.harness,init_code=x,_mask=mask.clone(),orig_code=tx.clone(),nb_sample=1,
                                      labels=torch.tensor([label]),w=mode,**self.params)
            y=self.traces[0].reshape_as(tx)
            check(len(self.traces)==3 and torch.equal(y[~mask],rx[~mask]) and torch.equal(self.traces[1],tx),'received IDs')
            check(self.calls==len(g[4])>0,'step count')
            check(float(g[5])==int(((y==tx)&mask).sum())/256 and int(g[6])==int(mask.sum()),'masked score')
            return y,self.calls


def run(shard):
    plan=read(PLAN)
    digest=sha(PLAN)
    check(plan['runner_sha256']==sha(Path(__file__)) and plan['stage79_runner_sha256']==sha(Path(first.__file__)),'script')
    check(sha(BASE)==plan['stage80_plan_sha256']==BASE_SHA and sha(AUDIT)==plan['stage80_audit_sha256'],'parent')
    check(plan['class_mode']==0 and plan['dummy_label']==0 and plan['path']=='receiver_crc_without_cmi','arm')
    for k,v in plan['source_sha256'].items():check(sha(RUN/k)==v,k)
    gen=Generator(plan)
    torch=gen.torch
    print('Ready',shard,torch.__version__,os.getpid(),flush=True)
    for j,c in enumerate(plan['cases']):
        if (j//2)%3!=shard:continue
        key=c['key']
        target=OUT/(key+'.json')
        archive=target.with_suffix('.npz')
        if target.exists():
            r=read(target)
            check(r['plan_sha256']==digest and r['key']==key and r['array_sha256']==sha(archive),key)
            continue
        start=time.monotonic()
        source=PHY/(c['stem']+'.npz')
        check(sha(source)==c['phy_sha256'],key)
        with np.load(source) as f:
            tx=torch.from_numpy(f['transmitted'].copy()).long().reshape(1,16,16)
            rx=torch.from_numpy(f['received'].copy()).long().reshape_as(tx)
            mask=torch.from_numpy(f['crc_token_mask'].copy()).bool().reshape_as(tx)
        y,steps=gen.generate(rx,tx,mask,c['seed'],0,0)
        probe=None
        if (c['image_index'],c['trial'],c['seed'])==(0,1,20261124):
            alt,n=gen.generate(rx,tx,mask,c['seed'],999,0)
            probe=torch.equal(y,alt) and n==steps
            check(probe,'dummy-label invariance')
        a,b=rx!=tx,y!=tx
        hits=int((~b&mask).sum())
        ids=y.numpy().reshape(-1).astype('<i4')
        prior=OLD/(c['stem']+'.npz')
        check(sha(prior)==c['reference_ids_sha256'],key)
        with np.load(prior) as f:diff=int(np.count_nonzero(ids!=f[plan['path']].reshape(-1)))
        if c['seed']==plan['seeds'][0]:check(diff==0,'reference mismatch')
        if not archive.exists():
            tmp=archive.with_suffix('.tmp')
            with tmp.open('wb') as f:np.savez_compressed(f,ids=ids)
            tmp.rename(archive)
        with np.load(archive) as f:check(np.array_equal(f['ids'],ids),'orphan array differs')
        row=dict(c,origin='fresh',plan_sha256=digest,ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),array_sha256=sha(archive),
                 masked=int(mask.sum()),before=int(a.sum()),after=int(b.sum()),repaired=int((a&~b).sum()),
                 spoiled=int((~a&b).sum()),masked_correct=hits,ter_af=hits/256,steps=steps,dropped_steps=steps,
                 dummy_label=0,probe_999_exact=probe,unmasked_errors=int((~mask&b).sum()),changed_vs_historical=diff,
                 torch_version=torch.__version__,shard=shard,worker_pid=os.getpid(),elapsed_seconds=time.monotonic()-start)
        save(target,row)
        print(key,'changed',diff,'probe',probe,'time',round(row['elapsed_seconds'],2),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true')
    mode.add_argument('--shard',type=int,choices=range(3))
    args=cli.parse_args()
    if args.prepare:prepare()
    else:run(args.shard)
